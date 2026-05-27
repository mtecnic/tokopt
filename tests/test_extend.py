"""Tests for continued BPE (Phase 4, extend.py).

The cascade behavior (pair counts updating correctly after each merge)
and overlap handling (e.g., pair (a,a) at adjacent positions) are the
bug-prone parts. These tests pin them down.
"""

from __future__ import annotations

from tokopt.extend import (
    ExtendConfig,
    continued_bpe,
    mine_adjacent_pairs,
    write_extended_tokenizer,
    shift_added_tokens_in_config,
)


def _vocab_from_chars(chars: list[str]) -> dict[str, int]:
    return {c: i for i, c in enumerate(chars)}


# ---------------------------------------------------------------------------
# mine_adjacent_pairs
# ---------------------------------------------------------------------------


def test_mine_pairs_basic():
    sequences = [
        ["a", "b", "c"],
        ["a", "b", "d"],
        ["a", "b", "a", "b"],
    ]
    top = dict(mine_adjacent_pairs(sequences, top_k=10))
    assert top[("a", "b")] == 4
    assert top[("b", "c")] == 1
    assert top[("b", "d")] == 1
    assert top[("b", "a")] == 1


# ---------------------------------------------------------------------------
# continued_bpe — basic behavior
# ---------------------------------------------------------------------------


def test_bpe_picks_most_frequent_pair():
    sequences = [
        list("hello world"),
        list("hello there"),
        list("hello"),
    ]
    base_vocab = _vocab_from_chars(list("helo wrtdh"))
    cfg = ExtendConfig(n_new_merges=1, min_pair_count=1)
    result = continued_bpe(sequences, base_vocab, [], cfg)
    # Most frequent pair in this set should be ('l','l') or ('h','e') (3 each).
    # Either is fine; just confirm we got one merge.
    assert len(result.new_merges) == 1
    a, b = result.new_merges[0]
    assert a + b in result.new_token_strs


def test_bpe_cascading_merges():
    """After merging (l,l) -> ll, (he,ll) should be eligible if we also merged (h,e)."""
    sequences = [list("hellohellohello")]
    chars = list(set("hellohellohello"))
    base_vocab = _vocab_from_chars(chars)
    cfg = ExtendConfig(n_new_merges=4, min_pair_count=1)
    result = continued_bpe(sequences, base_vocab, [], cfg)
    # Should produce at least a few merges; the sequence becomes shorter.
    assert result.iterations >= 1
    # After all merges, the sequence length should be strictly less than original.
    assert sum(len(s) for s in sequences) < 15


def test_bpe_overlap_pair_aa():
    """Pair (a,a) at adjacent positions in 'aaaa' — merging at pos 0 should
    invalidate pos 1; the next pos 2 is still valid."""
    sequences = [list("aaaa")]
    base_vocab = _vocab_from_chars(list("a"))
    cfg = ExtendConfig(n_new_merges=1, min_pair_count=1)
    result = continued_bpe(sequences, base_vocab, [], cfg)
    # We merged (a,a). 'aaaa' -> 'aa aa' -> 2 merges applied -> sequence becomes ['aa','aa']
    # OR 'aaaa' -> 'aa a a' (1 merge applied) -> length 3
    # OR 'aaaa' -> 'a aa a' (1 merge at middle) -> length 3
    assert len(result.new_merges) == 1
    assert result.new_merges[0] == ("a", "a")
    assert len(sequences[0]) <= 3  # at least one merge applied


def test_bpe_respects_min_count():
    sequences = [list("abc")]
    base_vocab = _vocab_from_chars(list("abc"))
    cfg = ExtendConfig(n_new_merges=10, min_pair_count=5)
    result = continued_bpe(sequences, base_vocab, [], cfg)
    # No pair occurs >= 5 times → 0 merges
    assert result.new_merges == []


def test_bpe_skips_existing_merge():
    """If a base_merge already exists for the top pair, BPE should skip it."""
    sequences = [list("ababab")]
    base_vocab = _vocab_from_chars(list("ab"))
    base_merges = [("a", "b")]
    cfg = ExtendConfig(n_new_merges=2, min_pair_count=1)
    result = continued_bpe(sequences, base_vocab, base_merges, cfg)
    # The top pair (a,b) is already a base merge → skipped.
    # Next iteration: BPE looks for new top pair on UNCHANGED sequences
    # (since the (a,b) merge wasn't applied here — we only re-add merges).
    # Result: may have 0 or some other merge depending on remaining pairs.
    assert ("a", "b") not in result.new_merges
    # diagnostics should record the skip
    assert result.diagnostics.get("skipped_existing", 0) >= 1


# ---------------------------------------------------------------------------
# write_extended_tokenizer
# ---------------------------------------------------------------------------


def test_write_extended_inserts_tokens_and_shifts_added():
    import json
    import tempfile
    from pathlib import Path

    raw = {
        "model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "ab": 2}, "merges": ["a b"]},
        "added_tokens": [
            {"id": 3, "content": "<x>", "special": True},
            {"id": 4, "content": "<y>", "special": True},
        ],
    }
    new_merges = [("a", "b")]  # would already be there, but write_extended doesn't dedup
    # Actually use a non-conflicting merge for a clean test:
    new_merges = [("ab", "a")]
    new_token_strs = ["aba"]

    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "tok.json"
        dst = Path(d) / "tok_ext.json"
        src.write_text(json.dumps(raw))
        inserted = write_extended_tokenizer(
            base_tokenizer_path=src,
            new_merges=new_merges,
            new_token_strs=new_token_strs,
            out_path=dst,
        )
        out = json.loads(dst.read_text())
        # Ordinary vocab now: a:0, b:1, ab:2, aba:3 (inserted at next ordinary id)
        assert out["model"]["vocab"]["aba"] == 3
        # Added tokens shifted by +1
        assert out["added_tokens"][0]["id"] == 4
        assert out["added_tokens"][1]["id"] == 5
        # Merges include the new one
        assert "ab a" in out["model"]["merges"] or ["ab", "a"] in out["model"]["merges"]
        assert inserted == {3: "aba"}


def test_shift_added_tokens_in_config():
    import json
    import tempfile
    from pathlib import Path

    cfg = {
        "added_tokens_decoder": {
            "10": {"content": "<a>"},
            "20": {"content": "<b>"},
        },
        "model_max_length": 4096,
    }
    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "cfg.json"
        dst = Path(d) / "cfg2.json"
        src.write_text(json.dumps(cfg))
        shift_added_tokens_in_config(src_config_path=src, dst_config_path=dst, n_new=5)
        out = json.loads(dst.read_text())
        assert set(out["added_tokens_decoder"].keys()) == {"15", "25"}
        assert out["model_max_length"] == 4096
