"""Phase 2b (surgery) — slice embedding + LM head on CPU, save sliced model.

CPU-only. Uses ~16GB RAM peak. The model is loaded once, sliced in place,
and saved. Sanity inference is deferred to 04_sanity.py (needs a GPU).
"""

from __future__ import annotations

import shutil
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from tokopt.surgery import load_id_map, save_sliced_model, slice_embeddings

EXP_ROOT = Path("/data/tokopt/experiments/qwen3.5-4b-code")
MODEL = "Qwen/Qwen3.5-4B"
TOK_DIR = EXP_ROOT / "tokenizers" / "pruned"
MODEL_OUT = EXP_ROOT / "checkpoints" / "pruned"


def main() -> None:
    id_map_path = TOK_DIR / "id_map.json"
    if not id_map_path.exists():
        raise SystemExit(f"{id_map_path} missing — run 02_prune.py first")

    print(f"[surgery] loading {MODEL} on CPU (bf16)...")
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        MODEL,
        dtype=torch.bfloat16,
        device_map={"": "cpu"},
        low_cpu_mem_usage=True,
    )
    print(f"[surgery] loaded in {time.time()-t0:.1f}s")
    base_vocab = model.get_input_embeddings().weight.shape[0]
    print(f"[surgery] base vocab embedding rows: {base_vocab:,}")

    id_map = load_id_map(id_map_path)
    expected_new = max(id_map.values()) + 1
    print(f"[surgery] id_map: {len(id_map):,} entries -> new vocab size {expected_new:,}")

    # Sanity: id_map values must be contiguous [0, n)
    new_ids = sorted(id_map.values())
    assert new_ids == list(range(len(id_map))), "id_map values not contiguous"

    sr = slice_embeddings(model, id_map)
    print(f"[surgery] sliced: {sr.old_vocab_size:,} -> {sr.new_vocab_size:,} tied={sr.tied}")

    # Verify tie preservation
    in_emb = model.get_input_embeddings()
    out_emb = model.get_output_embeddings() or in_emb
    same_ptr = in_emb.weight.data_ptr() == out_emb.weight.data_ptr()
    assert same_ptr == sr.tied, f"tied-ness changed: pre={sr.tied} post={same_ptr}"
    print(f"[surgery] tie verified: input/output share weight = {same_ptr}")

    # Verify config updated
    cfg = model.config
    if hasattr(cfg, "text_config"):
        assert cfg.text_config.vocab_size == sr.new_vocab_size, "text_config.vocab_size mismatch"
    if hasattr(cfg, "vocab_size"):
        assert cfg.vocab_size == sr.new_vocab_size, "vocab_size mismatch"
    print(f"[surgery] config.vocab_size = {sr.new_vocab_size}")

    # Save
    print(f"[surgery] saving sliced model to {MODEL_OUT}...")
    save_sliced_model(model, MODEL_OUT)

    # Copy pruned tokenizer alongside, for self-contained loading
    MODEL_OUT.mkdir(parents=True, exist_ok=True)
    for f in TOK_DIR.glob("*"):
        shutil.copy(f, MODEL_OUT / f.name)
    print(f"[surgery] done. checkpoint: {MODEL_OUT}")

    # Quick size summary
    files = sorted(MODEL_OUT.glob("*.safetensors"))
    total_mb = sum(f.stat().st_size for f in files) / 1e6
    print(f"[surgery] {len(files)} safetensors shards, {total_mb:.0f} MB total")


if __name__ == "__main__":
    main()
