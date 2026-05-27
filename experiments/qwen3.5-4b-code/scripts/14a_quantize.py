"""Phase 8c (part 1) — run llm-compressor to produce W4A16 quantized models.

Must run in .venv-quant (not .venv) because llm-compressor pins older
torch/transformers that aren't compatible with the rest of the pipeline.
Outputs are then evaluated separately in 14b_eval_quant.py from .venv.
"""

from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

EXP_ROOT = Path("/data/tokopt/experiments/qwen3.5-4b-code")
CALIB_JSONL = Path("/data/tokopt/data/code-corpus/calibration.jsonl")


def _pick_free_gpu(min_gb: float = 18.0) -> int:
    n = torch.cuda.device_count()
    best, best_free = -1, 0
    for i in range(n):
        free, _ = torch.cuda.mem_get_info(i)
        if free > best_free:
            best_free, best = free, i
    if best_free / 1e9 < min_gb:
        raise SystemExit(f"need {min_gb}GB free; best GPU {best} ({best_free/1e9:.1f}GB)")
    return best


def _iter_jsonl_text(path: Path):
    import json
    with path.open() as f:
        for line in f:
            yield json.loads(line)["text"]


def _make_calibration_dataset(tokenizer, n_samples: int = 128, max_len: int = 2048):
    from datasets import Dataset
    samples = []
    for n, text in enumerate(_iter_jsonl_text(CALIB_JSONL)):
        if n >= n_samples * 3:
            break
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) < 64:
            continue
        ids = ids[:max_len]
        samples.append({"input_ids": ids, "attention_mask": [1] * len(ids)})
        if len(samples) >= n_samples:
            break
    return Dataset.from_list(samples)


def quantize_one(src_model: str | Path, out_dir: Path, gpu: int,
                 n_calib: int = 128, max_len: int = 2048) -> None:
    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import GPTQModifier

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n[awq] === {src_model} -> {out_dir} ===")
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        src_model, dtype=torch.bfloat16, device_map=f"cuda:{gpu}", low_cpu_mem_usage=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(src_model)
    print(f"[awq] loaded in {time.time()-t0:.1f}s")

    calib = _make_calibration_dataset(tokenizer, n_calib, max_len)
    print(f"[awq] calib samples: {len(calib)}")

    recipe = GPTQModifier(
        targets="Linear",
        scheme="W4A16",
        ignore=["lm_head", "re:.*linear_attn.*"],
    )
    t0 = time.time()
    oneshot(
        model=model,
        processor=tokenizer,
        dataset=calib,
        recipe=recipe,
        output_dir=str(out_dir),
        max_seq_length=max_len,
        num_calibration_samples=len(calib),
    )
    print(f"[awq] quantized in {time.time()-t0:.1f}s")

    src_path = Path(src_model) if Path(src_model).exists() else None
    if src_path:
        for f in src_path.glob("*"):
            if f.suffix in (".json", ".jinja"):
                if not (out_dir / f.name).exists():
                    shutil.copy(f, out_dir / f.name)
    print(f"[awq] saved")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-calib", type=int, default=128)
    ap.add_argument("--max-len", type=int, default=2048)
    args = ap.parse_args()

    gpu = _pick_free_gpu()
    print(f"[awq] GPU {gpu}")

    targets = {
        "baseline":  ("Qwen/Qwen3.5-4B",
                      EXP_ROOT / "checkpoints" / "baseline-awq-w4a16"),
        "ext_cal75": (str(EXP_ROOT / "checkpoints" / "ext10k-mergetree-cal75-from-overlay"),
                      EXP_ROOT / "checkpoints" / "ext10k-mergetree-cal75-awq-w4a16"),
    }

    for label, (src, out) in targets.items():
        if (out / "config.json").exists():
            print(f"[awq] {label}: already exists at {out}, skipping")
            continue
        quantize_one(src, out, gpu, args.n_calib, args.max_len)
    print("\n[awq] all done. Run 14b_eval_quant.py from main venv to measure PPL.")


if __name__ == "__main__":
    main()
