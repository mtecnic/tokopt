"""AWQ/GPTQ interaction check (Phase 8, Step 19).

For both original-tokenizer and optimized-tokenizer models, run identical
AWQ and GPTQ settings and compare post-quantization perplexity degradation.
A negligible gap confirms tokenizer optimization composes cleanly with
weight quantization (paper §5.6).

CRITICAL: re-tokenize the AWQ calibration corpus per tokenizer. The
activation statistics that drive outlier detection depend on tokenization.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class QuantSpec:
    method: str        # "awq" | "gptq"
    bits: int
    group_size: int
    calibration_set: str  # path to held-out text
