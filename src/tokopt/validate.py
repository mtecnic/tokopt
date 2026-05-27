"""Validation pipeline: round-trip correctness, compression metrics,
behavioral preservation, pathological failure detection (paper §3.7).

Used after Phase 2 (pruning-only), Phase 5 (extension zero-shot), and
Phase 7 (calibrated).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CompressionMetrics:
    nsl: float                 # normalized sequence length vs baseline
    bytes_per_token: float
    fertility: float           # tokens per word


def roundtrip_ok(tokenizer, texts: list[str]) -> tuple[int, list[str]]:
    """Return (n_ok, failures). decode(encode(x)) must equal x."""
    failures: list[str] = []
    ok = 0
    for t in texts:
        ids = tokenizer.encode(t, add_special_tokens=False)
        rt = tokenizer.decode(ids, skip_special_tokens=False)
        if rt == t:
            ok += 1
        else:
            failures.append(t)
    return ok, failures
