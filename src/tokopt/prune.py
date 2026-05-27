"""Script-aware and leaf-aware structural pruning (Phase 2, Steps 5-6).

Operates on a HuggingFace fast-tokenizer JSON (byte-level BPE).
Pure transformation: does not touch the model. Embedding surgery is in
surgery.py.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from tokopt.analyze import classify_token

# ---------------------------------------------------------------------------
# Tokenizer JSON IO
# ---------------------------------------------------------------------------


@dataclass
class TokenizerData:
    """Mutable view of a HF fast-tokenizer.json suitable for surgery."""

    raw: dict                                # full tokenizer.json
    vocab: dict[str, int]                    # token string -> id
    merges: list[tuple[str, str]]            # (left, right) pairs
    added_tokens: list[dict]                 # special tokens / added_tokens entries
    special_ids: frozenset[int]              # never-drop
    byte_fallback_ids: frozenset[int]        # never-drop


def load_tokenizer_data(tokenizer_json_path: Path) -> TokenizerData:
    raw = json.loads(Path(tokenizer_json_path).read_text())
    model = raw["model"]
    vocab: dict[str, int] = dict(model["vocab"])
    # Merges are stored as "left right" strings; split on literal space.
    merges_raw = model["merges"]
    merges: list[tuple[str, str]] = []
    for m in merges_raw:
        # Some HF versions use lists, some strings
        if isinstance(m, list):
            assert len(m) == 2
            merges.append((m[0], m[1]))
        else:
            left, right = m.split(" ", 1)
            merges.append((left, right))

    added = list(raw.get("added_tokens", []))
    special_ids = frozenset(int(a["id"]) for a in added if a.get("special"))

    # Byte-fallback: the 256 ByteLevel alphabet characters that appear as
    # single-char vocab entries. We import lazily to avoid pulling tokenizers
    # at module import time.
    from tokenizers.pre_tokenizers import ByteLevel

    byte_alphabet = set(ByteLevel.alphabet())
    byte_fb_ids = frozenset(
        tid for tok, tid in vocab.items() if len(tok) == 1 and tok in byte_alphabet
    )

    return TokenizerData(
        raw=raw,
        vocab=vocab,
        merges=merges,
        added_tokens=added,
        special_ids=special_ids,
        byte_fallback_ids=byte_fb_ids,
    )


# ---------------------------------------------------------------------------
# Iterative leaf prune
# ---------------------------------------------------------------------------


@dataclass
class PruneConfig:
    keep_scripts: frozenset[str]
    freq_threshold: int = 0          # drop tokens with corpus freq <= this
    max_iterations: int = 50
    always_keep_ids: frozenset[int] = field(default_factory=frozenset)
    always_keep_byte_fallback: bool = True


@dataclass
class PruneResult:
    kept_ids: list[int]
    dropped_ids: list[int]
    kept_merges: list[tuple[str, str]]
    iterations: int
    drop_reasons: dict[str, int]


def find_leaves(vocab: dict[str, int], merges: list[tuple[str, str]]) -> set[int]:
    """A leaf token never appears as a left or right input to any merge."""
    consumed: set[str] = set()
    for a, b in merges:
        consumed.add(a)
        consumed.add(b)
    return {tid for tok, tid in vocab.items() if tok not in consumed}


def iterative_leaf_prune(
    *,
    td: TokenizerData,
    drop_predicate: Callable[[int, str], bool],
    cfg: PruneConfig,
) -> PruneResult:
    """Repeatedly drop tokens that are (a) leaves and (b) match drop_predicate.

    After each pass, re-derive the leaf set (tokens orphaned by the
    just-dropped merges become new leaves). Repeat until fixpoint or
    max_iterations.

    drop_predicate(token_id, token_str) -> bool
    """
    always_keep = set(cfg.always_keep_ids) | set(td.special_ids)
    if cfg.always_keep_byte_fallback:
        always_keep |= set(td.byte_fallback_ids)

    current_vocab = dict(td.vocab)
    current_merges = list(td.merges)
    dropped: list[int] = []
    reasons = {"by_predicate": 0, "merge_dependent": 0}

    initial_vocab_keys = set(current_vocab.keys())

    for it in range(cfg.max_iterations):
        leaves = find_leaves(current_vocab, current_merges)
        to_drop = [
            tid
            for tok, tid in current_vocab.items()
            if tid in leaves
            and tid not in always_keep
            and drop_predicate(tid, tok)
        ]
        if not to_drop:
            break
        dropped_set = set(to_drop)
        dropped.extend(to_drop)
        if it == 0:
            reasons["by_predicate"] += len(to_drop)
        else:
            reasons["merge_dependent"] += len(to_drop)
        current_vocab = {t: i for t, i in current_vocab.items() if i not in dropped_set}
        kept_tokens = set(current_vocab.keys())
        # A merge (a,b) -> a+b is only valid if all three are still in vocab.
        # Dropping the output token must drop the merge; otherwise a and b
        # remain "consumed" and can never become leaves themselves.
        current_merges = [
            (a, b)
            for (a, b) in current_merges
            if a in kept_tokens and b in kept_tokens and (a + b) in kept_tokens
        ]
    else:
        it = cfg.max_iterations

    # Sanity: tokens that disappeared but were never in dropped (should be 0)
    final_keys = set(current_vocab.keys())
    extra_missing = initial_vocab_keys - final_keys - {
        tok for tok, tid in td.vocab.items() if tid in set(dropped)
    }
    assert not extra_missing, f"lost {len(extra_missing)} tokens without recording"

    return PruneResult(
        kept_ids=sorted(current_vocab.values()),
        dropped_ids=dropped,
        kept_merges=current_merges,
        iterations=it,
        drop_reasons=reasons,
    )


# ---------------------------------------------------------------------------
# Drop predicates
# ---------------------------------------------------------------------------


def predicate_script(
    keep_scripts: frozenset[str],
    *,
    decode_token: Callable[[str], str],
) -> Callable[[int, str], bool]:
    """Drop iff the token's script class is NOT in keep_scripts."""

    def pred(_tid: int, tok_str: str) -> bool:
        decoded = decode_token(tok_str)
        cls = classify_token(decoded)
        return cls not in keep_scripts

    return pred


def predicate_low_freq(
    freq: dict[int, int],
    threshold: int,
) -> Callable[[int, str], bool]:
    """Drop iff token's corpus frequency is <= threshold (0 means unseen)."""

    def pred(tid: int, _tok_str: str) -> bool:
        return freq.get(tid, 0) <= threshold

    return pred


def predicate_or(*preds: Callable[[int, str], bool]) -> Callable[[int, str], bool]:
    def pred(tid: int, tok_str: str) -> bool:
        return any(p(tid, tok_str) for p in preds)

    return pred


# ---------------------------------------------------------------------------
# Apply prune -> write new tokenizer.json
# ---------------------------------------------------------------------------


def _byte_to_unicode() -> dict[int, str]:
    """The canonical GPT-2 byte-level BPE byte -> unicode mapping.

    Printable ASCII / Latin-1 bytes map to themselves; non-printable bytes
    are shifted into a dedicated reserved range so that the byte-level
    pre-tokenizer never produces whitespace inside a token.
    """
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs, strict=True)}


def make_decoder(td: TokenizerData) -> Callable[[str], str]:
    """Return a fn that decodes a byte-level BPE vocab string to readable text."""
    b2u = _byte_to_unicode()
    char_to_byte = {c: b for b, c in b2u.items()}

    def decode(tok_str: str) -> str:
        try:
            byts = bytes(char_to_byte[c] for c in tok_str if c in char_to_byte)
            return byts.decode("utf-8", errors="replace")
        except Exception:
            return tok_str

    return decode


def apply_prune_to_tokenizer(
    td: TokenizerData,
    result: PruneResult,
    out_path: Path,
) -> dict[int, int]:
    """Write a new tokenizer.json with pruned vocab + remapped IDs.

    Returns the old_id -> new_id map (also written next to the tokenizer
    as id_map.json for surgery).

    Compaction strategy: preserve the relative ordering of kept IDs. The
    new ID is the position of the old ID in `sorted(kept_ids)`. Special
    tokens are appended at the end to mirror HF's added_tokens convention.
    """
    # Ordinary BPE vocab IDs that survived pruning, compacted starting at 0.
    # Added tokens are NEVER pruned (they were never in td.vocab in the first
    # place); they are appended sequentially after the ordinary tokens.
    ordinary_kept = sorted(result.kept_ids)
    id_map: dict[int, int] = {old: new for new, old in enumerate(ordinary_kept)}
    n_ord = len(ordinary_kept)
    all_added_ids = sorted(int(a["id"]) for a in td.added_tokens)
    for offset, old in enumerate(all_added_ids):
        id_map[old] = n_ord + offset

    # Rebuild raw tokenizer json
    new_raw = copy.deepcopy(td.raw)

    # Vocab: kept ordinary tokens, remapped IDs.
    inv_old_vocab = {v: k for k, v in td.vocab.items()}
    new_vocab = {
        inv_old_vocab[old]: new
        for old, new in id_map.items()
        if old in inv_old_vocab
    }
    new_raw["model"]["vocab"] = new_vocab

    # Merges: keep result.kept_merges as-is (they reference token strings, not IDs)
    if td.raw["model"]["merges"] and isinstance(td.raw["model"]["merges"][0], list):
        new_raw["model"]["merges"] = [[a, b] for a, b in result.kept_merges]
    else:
        new_raw["model"]["merges"] = [f"{a} {b}" for a, b in result.kept_merges]

    # added_tokens: all preserved with remapped IDs.
    new_added = []
    for a in td.added_tokens:
        a2 = dict(a)
        a2["id"] = id_map[int(a["id"])]
        new_added.append(a2)
    new_raw["added_tokens"] = new_added

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(new_raw, ensure_ascii=False))

    (out_path.parent / "id_map.json").write_text(
        json.dumps({str(k): v for k, v in id_map.items()})
    )
    return id_map


def rewrite_tokenizer_config(
    src_config_path: Path,
    dst_config_path: Path,
    id_map: dict[int, int],
) -> None:
    """Rewrite tokenizer_config.json so that added_tokens_decoder keys point
    to the new (remapped) IDs. AutoTokenizer reads added_tokens from here,
    not just from tokenizer.json, so the two must agree."""
    cfg = json.loads(Path(src_config_path).read_text())
    if "added_tokens_decoder" in cfg:
        old_atd = cfg["added_tokens_decoder"]
        new_atd: dict[str, dict] = {}
        for old_id_str, entry in old_atd.items():
            old_id = int(old_id_str)
            if old_id in id_map:
                new_atd[str(id_map[old_id])] = entry
        cfg["added_tokens_decoder"] = new_atd
    Path(dst_config_path).write_text(json.dumps(cfg, ensure_ascii=False, indent=2))
