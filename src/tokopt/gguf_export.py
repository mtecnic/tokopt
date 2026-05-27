"""Merge LoRA into base weights, convert to GGUF, quantize (Phase 9, Step 20).

The adapter must be merged *before* convert_hf_to_gguf.py so the GGUF
carries calibrated weights with no runtime adapter loading.
"""

from __future__ import annotations
