"""Corpus assembly and deterministic partitioning (Phase 1, Steps 1-2).

Sources are dataset-specific loaders that yield (source_id, text) tuples.
Partitioning is content-hash based so document placement is deterministic
across runs regardless of source ordering.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path


# ---------------------------------------------------------------------------
# Partitioning
# ---------------------------------------------------------------------------


def stable_partition_key(text: str) -> int:
    """Hash text to a stable [0, 1000) bucket for deterministic splits."""
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "big") % 1000


def partition(text: str, *, analysis: float, calibration: float) -> str:
    """Return one of 'analysis' | 'calibration' | 'heldout'.

    Splits are content-hash-based, so the same document always lands in
    the same bucket regardless of corpus assembly order.
    """
    bucket = stable_partition_key(text) / 1000.0
    if bucket < analysis:
        return "analysis"
    if bucket < analysis + calibration:
        return "calibration"
    return "heldout"


# ---------------------------------------------------------------------------
# Dedup
# ---------------------------------------------------------------------------


def doc_hash(text: str) -> str:
    """64-bit hash for exact-text dedup."""
    return hashlib.blake2b(text.encode("utf-8"), digest_size=8).hexdigest()


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------


def load_evol_codealpaca() -> Iterator[tuple[str, str]]:
    """111K code instruction-response pairs. instruction + output concatenated."""
    from datasets import load_dataset

    ds = load_dataset("theblackcat102/evol-codealpaca-v1", split="train")
    for row in ds:
        text = (row["instruction"] or "") + "\n\n" + (row["output"] or "")
        if text.strip():
            yield ("evol-codealpaca", text)


def load_xlam_function_calling() -> Iterator[tuple[str, str]]:
    """60K function-call examples. Render as 'query -> tools -> answer' text.

    Schema: query (str), tools (json), answers (json).
    """
    from datasets import load_dataset

    ds = load_dataset("Salesforce/xlam-function-calling-60k", split="train")
    for row in ds:
        parts = [f"User: {row.get('query', '')}"]
        if row.get("tools"):
            parts.append(f"Available tools:\n{row['tools']}")
        if row.get("answers"):
            parts.append(f"Function call:\n{row['answers']}")
        text = "\n\n".join(parts)
        if text.strip():
            yield ("xlam-fc-60k", text)


SOURCES = {
    "evol-codealpaca": load_evol_codealpaca,
    "xlam-fc-60k": load_xlam_function_calling,
}


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------


@dataclass
class AssemblyStats:
    source_counts: dict[str, int]
    dup_count: int
    bucket_counts: dict[str, int]
    total_chars: int


def assemble(
    sources: Iterable[str],
    out_dir: Path,
    *,
    analysis_frac: float = 0.70,
    calibration_frac: float = 0.15,
    min_chars: int = 32,
) -> AssemblyStats:
    """Stream sources, dedup by hash, partition by content, write JSONL.

    Output layout:
        out_dir/analysis.jsonl
        out_dir/calibration.jsonl
        out_dir/heldout.jsonl
        out_dir/stats.json
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {
        bucket: (out_dir / f"{bucket}.jsonl").open("w")
        for bucket in ("analysis", "calibration", "heldout")
    }

    seen: set[str] = set()
    source_counts: dict[str, int] = {}
    bucket_counts: dict[str, int] = dict.fromkeys(files, 0)
    dup_count = 0
    total_chars = 0

    try:
        for src in sources:
            loader = SOURCES[src]
            for source_id, text in loader():
                if len(text) < min_chars:
                    continue
                h = doc_hash(text)
                if h in seen:
                    dup_count += 1
                    continue
                seen.add(h)
                bucket = partition(text, analysis=analysis_frac, calibration=calibration_frac)
                files[bucket].write(json.dumps({"src": source_id, "text": text}) + "\n")
                bucket_counts[bucket] += 1
                source_counts[source_id] = source_counts.get(source_id, 0) + 1
                total_chars += len(text)
    finally:
        for f in files.values():
            f.close()

    stats = AssemblyStats(
        source_counts=source_counts,
        dup_count=dup_count,
        bucket_counts=bucket_counts,
        total_chars=total_chars,
    )
    (out_dir / "stats.json").write_text(
        json.dumps(
            {
                "source_counts": source_counts,
                "dup_count": dup_count,
                "bucket_counts": bucket_counts,
                "total_chars": total_chars,
                "config": {
                    "analysis_frac": analysis_frac,
                    "calibration_frac": calibration_frac,
                    "min_chars": min_chars,
                    "sources": list(sources),
                },
            },
            indent=2,
        )
    )
    return stats


def iter_jsonl_text(path: Path) -> Iterator[str]:
    """Yield text field from a JSONL corpus file."""
    with path.open() as f:
        for line in f:
            yield json.loads(line)["text"]
