"""Throughput benchmarking: vLLM continuous-batching + llama.cpp
(Phase 9, Step 20).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class BenchResult:
    backend: str
    tokens_per_sec: float
    kv_cache_mb: float
    peak_vram_mb: float
    prompts: int
    output_tokens: int
