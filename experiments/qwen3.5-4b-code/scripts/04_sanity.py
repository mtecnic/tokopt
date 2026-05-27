"""Phase 2c (sanity) — load pruned model on GPU, compare with baseline.

Requires a free GPU. Reports report at reports/04_sanity.md.
"""

from __future__ import annotations

import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

EXP_ROOT = Path("/data/tokopt/experiments/qwen3.5-4b-code")
MODEL = "Qwen/Qwen3.5-4B"
MODEL_OUT = EXP_ROOT / "checkpoints" / "pruned"
REPORTS = EXP_ROOT / "reports"

SANITY_PROMPTS = [
    "def fibonacci(n):\n    ",
    "# A python function that reverses a list:\ndef reverse(",
    "for i in range(10):\n    ",
    "import json\ndata = json.loads(",
    'curl -X POST https://api.example.com/v1/users \\\n  -H "Content-Type: ',
]


def _generate(model, tokenizer, prompt: str, max_new: int = 60) -> tuple[str, float]:
    enc = tokenizer(prompt, return_tensors="pt").to(model.device)
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=max_new,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    dt = time.time() - t0
    return tokenizer.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True), dt


def _free_gpu() -> int:
    """Pick the GPU with the most free memory; abort if none has > 9GB."""
    n = torch.cuda.device_count()
    best = -1
    best_free = 0
    for i in range(n):
        free, _ = torch.cuda.mem_get_info(i)
        if free > best_free:
            best_free = free
            best = i
    free_gb = best_free / 1e9
    if free_gb < 9:
        raise SystemExit(f"No GPU with enough free memory; best is GPU {best} ({free_gb:.1f} GB)")
    print(f"[sanity] using GPU {best} ({free_gb:.1f} GB free)")
    return best


def main() -> None:
    gpu = _free_gpu()
    device = f"cuda:{gpu}"

    print(f"[sanity] loading pruned model from {MODEL_OUT}...")
    pruned_model = AutoModelForCausalLM.from_pretrained(
        MODEL_OUT, dtype=torch.bfloat16, device_map=device
    )
    pruned_tok = AutoTokenizer.from_pretrained(MODEL_OUT)
    print(f"[sanity] pruned vocab: {pruned_model.get_input_embeddings().weight.shape[0]:,}")

    print("[sanity] running generation on pruned model...")
    pruned_outs = []
    for p in SANITY_PROMPTS:
        gen, dt = _generate(pruned_model, pruned_tok, p)
        pruned_outs.append((p, gen, dt))
        print(f"  prompt: {p!r}")
        print(f"  pruned: {gen!r}  [{dt:.2f}s]")

    del pruned_model
    torch.cuda.empty_cache()

    print(f"[sanity] loading baseline {MODEL}...")
    base_model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map=device)
    base_tok = AutoTokenizer.from_pretrained(MODEL)
    print("[sanity] running generation on baseline...")
    base_outs = []
    for p in SANITY_PROMPTS:
        gen, dt = _generate(base_model, base_tok, p)
        base_outs.append((p, gen, dt))
        print(f"  baseline: {gen!r}  [{dt:.2f}s]")

    lines = [
        f"# Phase 2c Sanity Report — {MODEL}\n",
        "## Generations (greedy, 60 new tokens)\n",
    ]
    for (p, pg, pdt), (_, bg, bdt) in zip(pruned_outs, base_outs, strict=True):
        lines += [
            f"### prompt: `{p!r}`\n",
            f"**pruned** ({pdt:.2f}s):\n",
            "```",
            pg,
            "```\n",
            f"**baseline** ({bdt:.2f}s):\n",
            "```",
            bg,
            "```\n",
        ]
    lines += [
        "## Pass criteria",
        "",
        "- Pruned outputs are coherent (no degenerate loops, no immediate gibberish).",
        "- Pruned and baseline are *similar in style* — small divergence is expected",
        "  even at greedy decoding because of dtype/sampling variance, but the",
        "  generations should be of comparable quality. Big quality drops indicate",
        "  the surgery clipped tokens the model actually relied on.",
        "",
    ]
    (REPORTS / "04_sanity.md").write_text("\n".join(lines))
    print(f"[sanity] report -> {REPORTS / '04_sanity.md'}")


if __name__ == "__main__":
    main()
