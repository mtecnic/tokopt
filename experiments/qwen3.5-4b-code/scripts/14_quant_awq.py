"""Phase 8c — AWQ W4A16 quantization via llm-compressor.

Quantizes baseline + calibrated to 4-bit AWQ, evaluates post-quant
bits/char on the same held-out corpus. The interaction check: is the
quant degradation (BF16 -> INT4) similar for baseline vs calibrated?
If yes, tokenizer-mod composes cleanly with weight quantization.

llm-compressor handles Qwen3.5's mixed full+linear attention via
compressed-tensors (newer than autoawq which doesn't support qwen3_5).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from tokopt.corpus import iter_jsonl_text

EXP_ROOT = Path("/data/tokopt/experiments/qwen3.5-4b-code")
REPORTS = EXP_ROOT / "reports"
CALIB_JSONL = Path("/data/tokopt/data/code-corpus/calibration.jsonl")
HELDOUT_JSONL = Path("/data/tokopt/data/code-corpus/heldout.jsonl")


def _pick_free_gpu(min_gb: float = 9.0) -> int:
    n = torch.cuda.device_count()
    best, best_free = -1, 0
    for i in range(n):
        free, _ = torch.cuda.mem_get_info(i)
        if free > best_free:
            best_free, best = free, i
    if best_free / 1e9 < min_gb:
        raise SystemExit(f"need {min_gb}GB free; best GPU {best} ({best_free/1e9:.1f}GB)")
    return best


def _make_calibration_dataset(tokenizer, n_samples: int = 128, max_len: int = 2048):
    """Build a small in-memory dataset of tokenized calibration samples."""
    from datasets import Dataset

    samples = []
    for n, text in enumerate(iter_jsonl_text(CALIB_JSONL)):
        if n >= n_samples * 3:  # take some extras since some may be too short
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
    """Quantize a single model to W4A16-asym via llm-compressor."""
    from llmcompressor.modifiers.quantization import GPTQModifier
    from llmcompressor.transformers import oneshot

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n[awq] === quantizing {src_model} -> {out_dir} ===")
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        src_model, dtype=torch.bfloat16, device_map=f"cuda:{gpu}", low_cpu_mem_usage=True
    )
    tokenizer = AutoTokenizer.from_pretrained(src_model)
    print(f"[awq] loaded in {time.time()-t0:.1f}s")

    calib = _make_calibration_dataset(tokenizer, n_samples=n_calib, max_len=max_len)
    print(f"[awq] calib samples: {len(calib)}")

    # W4A16 group-128 (typical AWQ-style config). Use GPTQ algorithm.
    recipe = GPTQModifier(
        targets="Linear",
        scheme="W4A16",
        ignore=["lm_head", "re:.*linear_attn.*"],  # skip linear-attn layers; AWQ-style head ignore
    )

    print("[awq] starting oneshot quantization...")
    t0 = time.time()
    oneshot(
        model=model,
        dataset=calib,
        recipe=recipe,
        output_dir=str(out_dir),
        max_seq_length=max_len,
        num_calibration_samples=len(calib),
    )
    print(f"[awq] quantized in {time.time()-t0:.1f}s")

    # llm-compressor saves the quantized model to output_dir automatically
    # Copy tokenizer for self-contained loading
    src_path = Path(src_model) if Path(src_model).exists() else None
    if src_path:
        for f in src_path.glob("*"):
            if f.suffix in (".json", ".jinja"):
                if not (out_dir / f.name).exists():
                    shutil.copy(f, out_dir / f.name)
    print(f"[awq] saved to {out_dir}")


@torch.no_grad()
def eval_bits_per_char(model_path: str | Path, texts: list[str], total_chars: int,
                       seq_len: int, batch_size: int, gpu: int) -> tuple[float, float, int]:
    """Compute bits/char on held-out text. Returns (ppl_self, bits_per_char, n_target_tokens)."""
    print(f"\n[eval] {model_path}")
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, device_map=f"cuda:{gpu}")
    model.eval()
    tok = AutoTokenizer.from_pretrained(model_path)
    print(f"[eval] loaded in {time.time()-t0:.1f}s")

    sequences = [tok.encode(t, add_special_tokens=False) for t in texts]
    eos = tok.eos_token_id
    buf, chunks = [], []
    for s in sequences:
        buf.extend(s)
        if eos is not None:
            buf.append(eos)
        while len(buf) >= seq_len:
            chunks.append(buf[:seq_len])
            buf = buf[seq_len:]

    total_loss_nats = 0.0
    total_target = 0
    for bs in range(0, len(chunks), batch_size):
        batch = chunks[bs : bs + batch_size]
        T = max(len(c) for c in batch)
        ids = torch.zeros(len(batch), T, dtype=torch.long, device=f"cuda:{gpu}")
        mask = torch.zeros(len(batch), T, dtype=torch.long, device=f"cuda:{gpu}")
        for b, c in enumerate(batch):
            ids[b, : len(c)] = torch.tensor(c, dtype=torch.long, device=f"cuda:{gpu}")
            mask[b, : len(c)] = 1
        labels = ids.clone()
        labels[mask == 0] = -100
        out = model(input_ids=ids, attention_mask=mask, labels=labels)
        n_target = (labels[:, 1:] != -100).sum().item()
        total_loss_nats += out.loss.item() * n_target
        total_target += n_target

    mean_loss = total_loss_nats / total_target
    ppl = math.exp(mean_loss)
    bpc = (total_loss_nats * math.log2(math.e)) / total_chars
    print(f"[eval]   PPL={ppl:.3f}  bits/char={bpc:.4f}  tokens={total_target:,}")
    del model
    torch.cuda.empty_cache()
    return ppl, bpc, total_target


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-calib", type=int, default=128)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--n-eval-docs", type=int, default=500)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--skip-quantize", action="store_true",
                    help="reuse existing quantized models")
    args = ap.parse_args()

    gpu = _pick_free_gpu(min_gb=18.0)
    print(f"[awq] GPU {gpu}")

    targets = {
        "baseline":  ("Qwen/Qwen3.5-4B",
                      EXP_ROOT / "checkpoints" / "baseline-awq-w4a16"),
        "ext_cal75": (str(EXP_ROOT / "checkpoints" / "ext10k-mergetree-cal75-from-overlay"),
                      EXP_ROOT / "checkpoints" / "ext10k-mergetree-cal75-awq-w4a16"),
    }

    # 1) Quantize each
    if not args.skip_quantize:
        for label, (src, out) in targets.items():
            if (out / "config.json").exists():
                print(f"[awq] {label}: already exists at {out}, skipping")
                continue
            quantize_one(src, out, gpu, args.n_calib, args.max_len)

    # 2) Evaluate BF16 and INT4 for each
    print(f"\n[eval] loading {args.n_eval_docs} held-out docs...")
    texts = list(iter_jsonl_text(HELDOUT_JSONL))[: args.n_eval_docs]
    total_chars = sum(len(t) for t in texts)
    print(f"[eval]   {len(texts)} docs, {total_chars:,} chars")

    results = []
    for label, (src, quant) in targets.items():
        print(f"\n[eval] === {label} ===")
        bf16_ppl, bf16_bpc, bf16_tok = eval_bits_per_char(
            src, texts, total_chars, args.seq_len, args.batch_size, gpu
        )
        int4_ppl, int4_bpc, int4_tok = eval_bits_per_char(
            quant, texts, total_chars, args.seq_len, args.batch_size, gpu
        )
        results.append({
            "label": label,
            "bf16_ppl": bf16_ppl, "bf16_bpc": bf16_bpc, "bf16_tok": bf16_tok,
            "int4_ppl": int4_ppl, "int4_bpc": int4_bpc, "int4_tok": int4_tok,
            "bpc_degradation": int4_bpc - bf16_bpc,
            "ppl_degradation_rel": int4_ppl / bf16_ppl - 1.0,
        })

    # 3) Report
    lines = [
        "# Phase 8c — AWQ W4A16 quantization interaction\n",
        f"- held-out docs: {len(texts):,}, chars: {total_chars:,}",
        f"- quantizer: llm-compressor GPTQModifier W4A16, calib n={args.n_calib}",
        "",
        "| model | BF16 PPL | INT4 PPL | BF16 bits/char | INT4 bits/char | Δ bits/char (quant cost) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| {r['label']} | {r['bf16_ppl']:.3f} | {r['int4_ppl']:.3f} "
            f"| {r['bf16_bpc']:.4f} | {r['int4_bpc']:.4f} "
            f"| **{r['bpc_degradation']:+.4f}** |"
        )
    if len(results) >= 2:
        a, b = results[0], results[1]
        lines += [
            "",
            "## Interaction verdict",
            "",
            f"- baseline quantization cost:  {a['bpc_degradation']:+.4f} bits/char",
            f"- calibrated quantization cost: {b['bpc_degradation']:+.4f} bits/char",
            f"- **delta: {b['bpc_degradation'] - a['bpc_degradation']:+.4f} bits/char**",
            "",
            "If |delta| is small, tokenizer modification does NOT meaningfully change",
            "the model's susceptibility to weight quantization. Paper §5.6's compositionality",
            "claim is supported.",
        ]
    out = REPORTS / "14_quant_awq.md"
    out.write_text("\n".join(lines))
    (REPORTS / "14_quant_awq.json").write_text(json.dumps({"results": results}, indent=2))
    print(f"\n[awq] -> {out}")


if __name__ == "__main__":
    main()
