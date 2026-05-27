"""LoRA calibration on embedding + LM head only (Phase 6, Step 16).

All transformer body layers frozen. Audit requires_grad on every parameter
before training begins — silent unfreezing is the #1 failure mode here.

Implementation lives here. Phase 6 will fill it.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CalibrationConfig:
    lora_rank: int = 16
    lora_alpha: int = 32
    target_modules: tuple[str, ...] = ("embed_tokens", "lm_head")
    epochs: int = 2
    batch_size: int = 4
    grad_accum: int = 8
    learning_rate: float = 1e-4
    max_seq_len: int = 4096
