"""Continued BPE extension on a pruned vocabulary (Phase 4, Steps 11-12).

Following Teaching Old Tokenizers New Words (2024): re-tokenize the
analysis corpus under the pruned vocab, then run additional BPE merges
on the resulting token-string sequences until a target number of new
merges is reached.

This implementation uses an incremental pair counter with a position
index to keep per-merge work proportional to the number of occurrences
of the merged pair (not corpus size). 5K merges over a few-million-token
sampled corpus completes in seconds.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ExtendConfig:
    n_new_merges: int = 5_000
    min_pair_count: int = 50
    corpus_token_budget: int | None = 2_000_000  # cap to keep BPE fast


@dataclass
class ExtendResult:
    new_merges: list[tuple[str, str]]               # in order added
    new_token_strs: list[str]                       # concatenations, parallel to new_merges
    final_vocab_size: int
    iterations: int
    last_count: int = 0                             # frequency of the last merge
    diagnostics: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Candidate mining (informational only)
# ---------------------------------------------------------------------------


def mine_adjacent_pairs(
    sequences: Iterable[list[str]],
    *,
    top_k: int = 20_000,
) -> list[tuple[tuple[str, str], int]]:
    """Single-pass top-K adjacent pair frequencies.

    Used to dump a human-inspectable list of extension candidates
    before running the actual BPE pass.
    """
    counter: Counter[tuple[str, str]] = Counter()
    for seq in sequences:
        for i in range(len(seq) - 1):
            counter[(seq[i], seq[i + 1])] += 1
    return counter.most_common(top_k)


# ---------------------------------------------------------------------------
# Continued BPE — incremental updates
# ---------------------------------------------------------------------------


def continued_bpe(
    sequences: list[list[str]],
    base_vocab: dict[str, int],
    base_merges: list[tuple[str, str]],
    cfg: ExtendConfig,
) -> ExtendResult:
    """Continue BPE training from (base_vocab, base_merges) on `sequences`.

    `sequences` is mutated in place — each sub-list ends up with merged
    tokens replacing their adjacent constituents.

    Returns the ordered list of new merges and the resulting tokens.
    """
    # ----- Init: pair counts + position index -----
    pair_counts: Counter[tuple[str, str]] = Counter()
    pair_positions: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)

    for seq_id, seq in enumerate(sequences):
        for i in range(len(seq) - 1):
            pair = (seq[i], seq[i + 1])
            pair_counts[pair] += 1
            pair_positions[pair].append((seq_id, i))

    # ----- Existing vocab + merges (so we don't re-create what's already there) -----
    vocab: dict[str, int] = dict(base_vocab)
    next_id = max(vocab.values()) + 1 if vocab else 0
    existing_merge_set: set[tuple[str, str]] = set(base_merges)

    new_merges: list[tuple[str, str]] = []
    new_token_strs: list[str] = []
    diagnostics = {"skipped_existing": 0, "skipped_low_count": 0}

    for step in range(cfg.n_new_merges):
        if not pair_counts:
            break

        # most_common(1) is O(unique_pairs) per call. Fine up to ~100K pairs.
        best_pair, best_count = pair_counts.most_common(1)[0]
        if best_count < cfg.min_pair_count:
            diagnostics["skipped_low_count"] += 1
            break

        # If the merge already exists in the base, skip (shouldn't happen on a
        # well-pruned vocab, but be defensive).
        if best_pair in existing_merge_set:
            diagnostics["skipped_existing"] += 1
            del pair_counts[best_pair]
            pair_positions.pop(best_pair, None)
            continue

        a, b = best_pair
        new_token = a + b

        if new_token in vocab:
            del pair_counts[best_pair]
            pair_positions.pop(best_pair, None)
            continue

        # Commit merge
        vocab[new_token] = next_id
        next_id += 1
        existing_merge_set.add(best_pair)
        new_merges.append(best_pair)
        new_token_strs.append(new_token)

        # Process all positions of this pair
        positions = pair_positions.pop(best_pair)
        del pair_counts[best_pair]

        # Group by sequence, process descending index within each sequence
        # so earlier-index modifications don't invalidate later indices.
        by_seq: dict[int, list[int]] = defaultdict(list)
        for sid, i in positions:
            by_seq[sid].append(i)

        for sid, indices in by_seq.items():
            seq = sequences[sid]
            # Skip positions that have been invalidated (e.g. an earlier
            # merge in the same step consumed a neighbor).
            valid_indices = sorted(
                (i for i in indices if i + 1 < len(seq) and seq[i] == a and seq[i + 1] == b),
                reverse=True,
            )
            # Also handle overlap within the same sequence: if pair is (a, a)
            # and positions are [0, 1], merging at 0 invalidates 1.
            applied: set[int] = set()
            for i in valid_indices:
                if (i + 1) in applied or (i - 1) in applied:
                    continue
                # Decrement old adjacent pairs
                if i > 0:
                    left = (seq[i - 1], a)
                    pair_counts[left] -= 1
                    if pair_counts[left] <= 0:
                        pair_counts.pop(left, None)
                if i + 2 < len(seq):
                    right = (b, seq[i + 2])
                    pair_counts[right] -= 1
                    if pair_counts[right] <= 0:
                        pair_counts.pop(right, None)
                # Perform the merge in place
                seq[i] = new_token
                seq.pop(i + 1)
                applied.add(i)
                # Add new adjacent pairs
                if i > 0:
                    new_left = (seq[i - 1], new_token)
                    pair_counts[new_left] += 1
                    pair_positions[new_left].append((sid, i - 1))
                if i + 1 < len(seq):
                    new_right = (new_token, seq[i + 1])
                    pair_counts[new_right] += 1
                    pair_positions[new_right].append((sid, i))

    return ExtendResult(
        new_merges=new_merges,
        new_token_strs=new_token_strs,
        final_vocab_size=len(vocab),
        iterations=len(new_merges),
        last_count=best_count if new_merges else 0,
        diagnostics=diagnostics,
    )


# ---------------------------------------------------------------------------
# Extended tokenizer.json IO
# ---------------------------------------------------------------------------


def write_extended_tokenizer(
    *,
    base_tokenizer_path: Path,
    new_merges: list[tuple[str, str]],
    new_token_strs: list[str],
    out_path: Path,
) -> dict[int, str]:
    """Append new tokens (after ordinary vocab, before added_tokens) and
    new merges to the base tokenizer.json. Re-numbers added_tokens to keep
    them contiguous at the end.

    Returns a {new_id: new_token_str} mapping for the inserted tokens.
    """
    raw = json.loads(Path(base_tokenizer_path).read_text())
    model = raw["model"]
    vocab: dict[str, int] = dict(model["vocab"])
    added = list(raw.get("added_tokens", []))

    # Ordinary vocab spans [0, n_ord). Added tokens currently sit at
    # [n_ord, n_ord + n_added). Insert new tokens at [n_ord, n_ord + n_new),
    # shifting added tokens to [n_ord + n_new, ...).
    n_ord = max(vocab.values()) + 1 if vocab else 0
    inserted: dict[int, str] = {}
    for offset, tok_str in enumerate(new_token_strs):
        new_id = n_ord + offset
        if tok_str in vocab:
            raise ValueError(f"new token {tok_str!r} already in base vocab")
        vocab[tok_str] = new_id
        inserted[new_id] = tok_str

    n_new = len(new_token_strs)

    # Shift added tokens
    shifted_added = []
    for a in added:
        a2 = dict(a)
        a2["id"] = int(a["id"]) + n_new
        shifted_added.append(a2)

    # Merges: append new ones
    if model["merges"] and isinstance(model["merges"][0], list):
        new_raw_merges = list(model["merges"]) + [[a, b] for a, b in new_merges]
    else:
        new_raw_merges = list(model["merges"]) + [f"{a} {b}" for a, b in new_merges]

    raw["model"]["vocab"] = vocab
    raw["model"]["merges"] = new_raw_merges
    raw["added_tokens"] = shifted_added

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(raw, ensure_ascii=False))
    return inserted


def shift_added_tokens_in_config(
    *,
    src_config_path: Path,
    dst_config_path: Path,
    n_new: int,
) -> None:
    """Shift every id in tokenizer_config.json's added_tokens_decoder by n_new."""
    cfg = json.loads(Path(src_config_path).read_text())
    if "added_tokens_decoder" in cfg:
        shifted = {
            str(int(old) + n_new): entry
            for old, entry in cfg["added_tokens_decoder"].items()
        }
        cfg["added_tokens_decoder"] = shifted
    Path(dst_config_path).write_text(json.dumps(cfg, ensure_ascii=False, indent=2))
