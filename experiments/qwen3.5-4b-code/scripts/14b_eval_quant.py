"""Phase 8c (part 2) — evaluate BF16 + INT4 PPL for baseline vs calibrated.

Runs in the main .venv (transformers 5.x with qwen3_5 support).
Assumes 14a_quantize.py has already produced the quantized models.
Reports the quant interaction: is the BF16→INT4 degradation similar
for baseline vs calibrated?
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from tokopt.corpus import iter_jsonl_text

EXP_ROOT = Path("/data/tokopt/experiments/qwen3.5-4b-code")
REPORTS = EXP_ROOT / "reports"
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


@torch.no_grad()
def eval_bits_per_char(model_path: str | Path, texts: list[str], total_chars: int,
                       seq_len: int, batch_size: int, gpu: int) -> tuple[float, float, int]:
    print(f"\n[eval] {model_path}")
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, device_map=f"cuda:{gpu}",
    )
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

    total_loss = 0.0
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
        n_t = (labels[:, 1:] != -100).sum().item()
        total_loss += out.loss.item() * n_t
        total_target += n_t

    ppl = math.exp(total_loss / total_target)
    bpc = (total_loss * math.log2(math.e)) / total_chars
    print(f"[eval]   PPL={ppl:.3f}  bits/char={bpc:.4f}  tokens={total_target:,}")
    del model
    torch.cuda.empty_cache()
    return ppl, bpc, total_target


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-docs", type=int, default=500)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=2)
    args = ap.parse_args()

    gpu = _pick_free_gpu()

    texts = list(iter_jsonl_text(HELDOUT_JSONL))[: args.n_docs]
    total_chars = sum(len(t) for t in texts)
    print(f"[eval] {len(texts)} docs, {total_chars:,} chars")

    targets = {
        "baseline_bf16":  "Qwen/Qwen3.5-4B",
        "baseline_int4":  EXP_ROOT / "checkpoints" / "baseline-awq-w4a16",
        "ext_cal75_bf16": EXP_ROOT / "checkpoints" / "ext10k-mergetree-cal75-from-overlay",
        "ext_cal75_int4": EXP_ROOT / "checkpoints" / "ext10k-mergetree-cal75-awq-w4a16",
    }

    results = {}
    for label, p in targets.items():
        ppl, bpc, ntok = eval_bits_per_char(
            p, texts, total_chars, args.seq_len, args.batch_size, gpu
        )
        results[label] = {"ppl": ppl, "bits_per_char": bpc, "tokens": ntok}

    # Compose report
    bl_bpc = results["baseline_bf16"]["bits_per_char"]
    bl_int_bpc = results["baseline_int4"]["bits_per_char"]
    cal_bpc = results["ext_cal75_bf16"]["bits_per_char"]
    cal_int_bpc = results["ext_cal75_int4"]["bits_per_char"]
    bl_cost = bl_int_bpc - bl_bpc
    cal_cost = cal_int_bpc - cal_bpc
    interaction = cal_cost - bl_cost

    lines = [
        "# Phase 8c — AWQ W4A16 quantization interaction\n",
        f"- held-out docs: {len(texts):,}, chars: {total_chars:,}",
        "- quantizer: llm-compressor GPTQModifier W4A16",
        "",
        "| model | BF16 bits/char | INT4 bits/char | Δ (quant cost) |",
        "|---|---:|---:|---:|",
        f"| baseline    | {bl_bpc:.4f} | {bl_int_bpc:.4f} | **{bl_cost:+.4f}** |",
        f"| calibrated  | {cal_bpc:.4f} | {cal_int_bpc:.4f} | **{cal_cost:+.4f}** |",
        "",
        "## Interaction verdict",
        "",
        f"- baseline quant cost:    `{bl_cost:+.4f}` bits/char",
        f"- calibrated quant cost: `{cal_cost:+.4f}` bits/char",
        f"- **interaction delta:    `{interaction:+.4f}` bits/char**",
        "",
        "If |interaction| is small (e.g., < 0.005), tokenizer modification does NOT",
        "meaningfully change the model's susceptibility to weight quantization. The",
        "paper §5.6 compositionality claim is supported.",
    ]
    out = REPORTS / "14_quant_awq.md"
    out.write_text("\n".join(lines))
    (REPORTS / "14_quant_awq.json").write_text(json.dumps({"results": results}, indent=2))
    print(f"\n[eval] -> {out}")
    print(f"[eval] baseline quant cost: {bl_cost:+.4f} bpc, calibrated: {cal_cost:+.4f} bpc, "
          f"interaction: {interaction:+.4f}")


if __name__ == "__main__":
    main()
