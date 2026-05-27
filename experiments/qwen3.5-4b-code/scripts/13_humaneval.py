"""Phase 8b — HumanEval pass@1 on baseline vs calibrated.

Uses lm-eval-harness's openai_humaneval task. Pass@1 with greedy decoding
is the standard metric. Code execution happens in lm-eval's sandboxed
runner (HF_ALLOW_CODE_EVAL must be set).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

EXP_ROOT = Path("/data/tokopt/experiments/qwen3.5-4b-code")
REPORTS = EXP_ROOT / "reports"

# We compare three configurations: the original tokenizer/model, our
# calibrated extended model (with merged tokenizer), and pruned only.
TARGETS = [
    ("baseline",  "Qwen/Qwen3.5-4B"),
    ("pruned",    str(EXP_ROOT / "checkpoints" / "pruned")),
    ("ext_cal75", str(EXP_ROOT / "checkpoints" / "ext10k-mergetree-cal75-from-overlay")),
]


def _build_ext_cal75_ckpt() -> str:
    """Materialize ext10k-mergetree + step75 overlay as a full checkpoint
    so lm-eval can load it via HF model loader."""
    import shutil

    import torch
    from transformers import AutoModelForCausalLM

    out = EXP_ROOT / "checkpoints" / "ext10k-mergetree-cal75-from-overlay"
    if (out / "model.safetensors").exists() or any(out.glob("*.safetensors")):
        print(f"[he] ckpt already exists at {out}")
        return str(out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"[he] materializing ext_cal75 -> {out}")
    src = EXP_ROOT / "checkpoints" / "ext10k-mergetree"
    overlay = EXP_ROOT / "checkpoints" / "ext10k-mergetree-cal100" / "step00075" / "embed.pt"
    model = AutoModelForCausalLM.from_pretrained(src, dtype=torch.bfloat16,
                                                 device_map={"": "cpu"}, low_cpu_mem_usage=True)
    snap = torch.load(overlay, map_location="cpu")
    new_e = snap["embed.weight"].to(dtype=torch.bfloat16)
    with torch.no_grad():
        in_emb = model.get_input_embeddings()
        assert in_emb.weight.shape == new_e.shape
        in_emb.weight.data.copy_(new_e)
        out_emb = model.get_output_embeddings()
        if out_emb is not None and out_emb.weight.data_ptr() != in_emb.weight.data_ptr():
            out_emb.weight = in_emb.weight
    model.save_pretrained(out, safe_serialization=True)
    for f in src.glob("*"):
        if f.suffix in (".json", ".jinja"):
            shutil.copy(f, out / f.name)
    print(f"[he] materialized")
    return str(out)


def _run_lm_eval(label: str, model_arg: str, gpu: int, n_samples: int | None) -> dict:
    out_dir = REPORTS / f"13_humaneval_{label}"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n[he] === {label}: {model_arg} ===")
    env = os.environ.copy()
    env["HF_ALLOW_CODE_EVAL"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    cmd = [
        "lm-eval", "run",
        "--model", "hf",
        "--model_args", f"pretrained={model_arg},dtype=bfloat16",
        "--tasks", "humaneval",
        "--batch_size", "1",
        "--output_path", str(out_dir),
        "--log_samples",
        "--confirm_run_unsafe_code",
    ]
    if n_samples:
        cmd += ["--limit", str(n_samples)]
    t0 = time.time()
    result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=7200)
    dt = time.time() - t0
    print(f"[he] {label} done in {dt:.0f}s, exit={result.returncode}")
    if result.returncode != 0:
        print(f"[he] stderr (last 30):")
        for line in result.stderr.splitlines()[-30:]:
            print(" ", line)
        return {"label": label, "ok": False, "stderr_tail": result.stderr.splitlines()[-50:]}

    # Find lm-eval's results json
    res_files = sorted(out_dir.rglob("results_*.json"))
    if not res_files:
        return {"label": label, "ok": False, "note": "no results json"}
    res = json.loads(res_files[-1].read_text())
    task_res = res["results"].get("humaneval", {})
    pass1 = None
    for k in ("pass@1,create_test", "pass@1", "humaneval_pass@1"):
        if k in task_res:
            pass1 = task_res[k]
            break
    if pass1 is None:
        # Print all available keys for debugging
        print(f"[he] available metric keys: {list(task_res.keys())}")
    print(f"[he] {label} pass@1 = {pass1}")
    return {"label": label, "ok": True, "pass@1": pass1,
            "results_json": str(res_files[-1]),
            "wall_seconds": dt}


def _pick_free_gpu(min_gb: float = 9.0) -> int:
    import torch
    n = torch.cuda.device_count()
    best, best_free = -1, 0
    for i in range(n):
        free, _ = torch.cuda.mem_get_info(i)
        if free > best_free:
            best_free, best = free, i
    if best_free / 1e9 < min_gb:
        raise SystemExit(f"need {min_gb}GB free; best GPU {best} ({best_free/1e9:.1f}GB)")
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-samples", type=int, default=None,
                    help="cap problems (None = all 164)")
    ap.add_argument("--targets", nargs="*", default=["baseline", "ext_cal75"],
                    help="subset of {baseline,pruned,ext_cal75}")
    args = ap.parse_args()

    # Materialize ext_cal75 if it's in the target list
    target_map = dict(TARGETS)
    if "ext_cal75" in args.targets:
        target_map["ext_cal75"] = _build_ext_cal75_ckpt()

    gpu = _pick_free_gpu()
    print(f"[he] using GPU {gpu}")

    results = []
    for label in args.targets:
        r = _run_lm_eval(label, target_map[label], gpu, args.n_samples)
        results.append(r)

    # Summary report
    lines = ["# Phase 8b — HumanEval pass@1\n"]
    if args.n_samples:
        lines.append(f"- limit: {args.n_samples} problems (of 164)")
    else:
        lines.append("- all 164 problems")
    lines += ["", "| label | pass@1 | wall time |", "|---|---:|---:|"]
    for r in results:
        if r.get("ok"):
            lines.append(f"| {r['label']} | **{r['pass@1']:.3f}** | {r['wall_seconds']:.0f}s |")
        else:
            lines.append(f"| {r['label']} | FAILED | — |")
    out = REPORTS / "13_humaneval.md"
    out.write_text("\n".join(lines))
    (REPORTS / "13_humaneval.json").write_text(json.dumps({"results": results}, indent=2))
    print(f"\n[he] -> {out}")


if __name__ == "__main__":
    main()
