"""Unit tests for iterative leaf-aware pruning.

The cascade behavior is the bug-prone part: dropping a leaf can orphan
an upstream merge, making its other operand a new leaf eligible for the
next iteration. These tests pin down that behavior on small synthetic
vocabs.
"""

from __future__ import annotations

import pytest

from tokopt.prune import (
    PruneConfig,
    TokenizerData,
    find_leaves,
    iterative_leaf_prune,
)


def _td(
    vocab: dict[str, int],
    merges: list[tuple[str, str]],
    *,
    special_ids: frozenset[int] = frozenset(),
    byte_fb_ids: frozenset[int] = frozenset(),
) -> TokenizerData:
    return TokenizerData(
        raw={},
        vocab=vocab,
        merges=merges,
        added_tokens=[],
        special_ids=special_ids,
        byte_fallback_ids=byte_fb_ids,
    )


def test_find_leaves_basic():
    # tokens: a, b, c=a+b, d=c+a. a and b are consumed; c is consumed by d; d is leaf
    vocab = {"a": 0, "b": 1, "c": 2, "d": 3}
    merges = [("a", "b"), ("c", "a")]
    leaves = find_leaves(vocab, merges)
    assert leaves == {3}  # only d is never an input to anything


def test_iterative_drops_unused_leaves_only():
    # 'x' is a leaf with no consumers, droppable. 'a' is consumed so not a leaf.
    vocab = {"a": 0, "b": 1, "ab": 2, "x": 3}
    merges = [("a", "b")]
    td = _td(vocab, merges)
    cfg = PruneConfig(keep_scripts=frozenset())
    result = iterative_leaf_prune(td=td, drop_predicate=lambda tid, t: True, cfg=cfg)
    # x and ab are both leaves; both droppable on iteration 1.
    # Once ab is dropped, the merge (a,b) is removed, so a and b become leaves
    # and are dropped on iteration 2.
    assert set(result.dropped_ids) == {0, 1, 2, 3}
    assert result.iterations >= 2


def test_cascade_through_chain():
    # Chain: a, b, ab=a+b, c, abc=ab+c.
    # Drop only the *top* leaf 'abc' -> ab becomes leaf -> a, b, c orphaned.
    vocab = {"a": 0, "b": 1, "ab": 2, "c": 3, "abc": 4}
    merges = [("a", "b"), ("ab", "c")]
    td = _td(vocab, merges)

    cfg = PruneConfig(keep_scripts=frozenset())
    # Drop anything we're allowed to (i.e., not in always_keep).
    result = iterative_leaf_prune(td=td, drop_predicate=lambda tid, t: True, cfg=cfg)
    assert set(result.dropped_ids) == {0, 1, 2, 3, 4}


def test_always_keep_protects():
    vocab = {"a": 0, "b": 1, "ab": 2}
    merges = [("a", "b")]
    td = _td(vocab, merges, special_ids=frozenset({2}))  # 'ab' is "special"
    cfg = PruneConfig(keep_scripts=frozenset())
    result = iterative_leaf_prune(td=td, drop_predicate=lambda tid, t: True, cfg=cfg)
    # 'ab' is protected; merge (a,b) remains; therefore a and b are not leaves
    # and cannot be dropped.
    assert set(result.dropped_ids) == set()
    assert 2 not in set(result.dropped_ids)


def test_byte_fallback_protected():
    vocab = {"b0": 0, "b1": 1, "bx": 2}
    merges = [("b0", "b1")]
    td = _td(vocab, merges, byte_fb_ids=frozenset({0, 1, 2}))
    cfg = PruneConfig(keep_scripts=frozenset())
    result = iterative_leaf_prune(td=td, drop_predicate=lambda tid, t: True, cfg=cfg)
    assert set(result.dropped_ids) == set()  # all are byte fallback


def test_predicate_selective():
    # Three independent leaves; drop only the one with token-str length 4
    vocab = {"a": 0, "abcd": 1, "xy": 2}
    merges: list[tuple[str, str]] = []
    td = _td(vocab, merges)
    cfg = PruneConfig(keep_scripts=frozenset())
    result = iterative_leaf_prune(
        td=td, drop_predicate=lambda tid, t: len(t) == 4, cfg=cfg
    )
    assert set(result.dropped_ids) == {1}
    assert set(result.kept_ids) == {0, 2}


def test_id_compaction_via_apply():
    """After pruning, the JSON-writing step should compact ordinary IDs to [0, n)
    and append all added_tokens contiguously after them.

    Mirrors HF convention: added_tokens are NOT in td.vocab; they live only
    in raw['added_tokens']. They are never subject to pruning.
    """
    from pathlib import Path
    import tempfile

    from tokopt.prune import apply_prune_to_tokenizer, iterative_leaf_prune

    # Real-world setup: BPE vocab is 0..3, special token <spec> sits at id 4
    # but is NOT in model.vocab.
    bpe_vocab = {"a": 0, "b": 1, "ab": 2, "x": 3}
    merges = [("a", "b")]
    raw = {
        "model": {"type": "BPE", "vocab": dict(bpe_vocab), "merges": ["a b"]},
        "added_tokens": [{"id": 4, "content": "<spec>", "special": True}],
    }
    td = TokenizerData(
        raw=raw,
        vocab=bpe_vocab,  # special token NOT here
        merges=merges,
        added_tokens=raw["added_tokens"],
        special_ids=frozenset({4}),
        byte_fallback_ids=frozenset(),
    )

    cfg = PruneConfig(keep_scripts=frozenset())
    result = iterative_leaf_prune(
        td=td, drop_predicate=lambda tid, t: t == "x", cfg=cfg
    )
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "tokenizer.json"
        id_map = apply_prune_to_tokenizer(td, result, path)
        # ordinary {0,1,2} -> {0,1,2}; added {4} -> {3}
        assert id_map == {0: 0, 1: 1, 2: 2, 4: 3}
        import json as _json
        written = _json.loads(path.read_text())
        assert written["model"]["vocab"] == {"a": 0, "b": 1, "ab": 2}
        assert len(written["added_tokens"]) == 1
        assert written["added_tokens"][0]["id"] == 3
        assert written["added_tokens"][0]["content"] == "<spec>"


def test_rewrite_tokenizer_config_remaps_ids():
    from pathlib import Path
    import json as _json
    import tempfile

    from tokopt.prune import rewrite_tokenizer_config

    cfg = {
        "added_tokens_decoder": {
            "100": {"content": "<a>", "special": True},
            "200": {"content": "<b>", "special": True},
        },
        "model_max_length": 4096,
    }
    id_map = {100: 50, 200: 51}
    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "in.json"
        dst = Path(d) / "out.json"
        src.write_text(_json.dumps(cfg))
        rewrite_tokenizer_config(src, dst, id_map)
        rewritten = _json.loads(dst.read_text())
        assert set(rewritten["added_tokens_decoder"].keys()) == {"50", "51"}
        assert rewritten["added_tokens_decoder"]["50"]["content"] == "<a>"
        assert rewritten["model_max_length"] == 4096


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
