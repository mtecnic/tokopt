"""Measure emission rate@1/@2/@5 across a series of calibration checkpoints.

Loads the base extended model once, then for each snapshot in --snaps,
overlays the embed.pt weights and re-runs the harness. Produces a single
report with the full saturation curve from zero-shot through final step.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from tokopt.corpus import iter_jsonl_text
from tokopt.emission import (
    build_decomp_first_map,
    measure_emission_rate,
)

EXP_ROOT = Path("/data/tokopt/experiments/qwen3.5-4b-code")
PRUNED_TOK_DIR = EXP_ROOT / "tokenizers" / "pruned"
EXT_TOK = EXP_ROOT / "tokenizers" / "ext10k"
REPORTS = EXP_ROOT / "reports"
HELDOUT = Path("/data/tokopt/data/code-corpus/heldout.jsonl")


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path,
                    default=EXP_ROOT / "checkpoints" / "ext10k-mergetree",
                    help="base extended model (zero-shot, embedding will be overlaid)")
    ap.add_argument("--snaps", type=Path, nargs="*", default=[],
                    help="list of embed.pt snapshots to evaluate (in order)")
    ap.add_argument("--snap-labels", type=str, nargs="*", default=[],
                    help="parallel list of labels for snapshots")
    ap.add_argument("--include-baseline", action="store_true",
                    help="also measure the base (zero-shot) state first")
    ap.add_argument("--n-docs", type=int, default=500)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--out-tag", type=str, default="saturation")
    args = ap.parse_args()

    assert len(args.snaps) == len(args.snap_labels), "snaps and snap-labels must match"

    gpu = _pick_free_gpu()
    device = f"cuda:{gpu}"
    print(f"[sat] GPU {gpu}, base={args.base.name}, snapshots={len(args.snaps)}")

    print("[sat] loading base model...")
    model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16, device_map=device)
    model.eval()
    ext_tok = AutoTokenizer.from_pretrained(args.base)
    pre_tok = AutoTokenizer.from_pretrained(PRUNED_TOK_DIR)

    # Cache the original embed so we can restore between snapshots
    in_emb = model.get_input_embeddings()
    orig_embed = in_emb.weight.detach().clone()

    new_merges = json.loads((EXT_TOK / "new_merges.json").read_text())
    pruned_raw = json.loads((PRUNED_TOK_DIR / "tokenizer.json").read_text())
    n_ord = max(int(v) for v in pruned_raw["model"]["vocab"].values()) + 1
    new_ids = set(range(n_ord, n_ord + len(new_merges)))
    decomp = build_decomp_first_map(
        new_token_ids=new_ids, post_tokenizer=ext_tok, pre_tokenizer=pre_tok,
    )

    print(f"[sat] tokenizing {args.n_docs} held-out docs...")
    texts = list(iter_jsonl_text(HELDOUT))[: args.n_docs]
    sequences = [ext_tok.encode(t, add_special_tokens=False) for t in texts]
    total = sum(len(s) for s in sequences)
    opps = sum(1 for s in sequences for t in s if t in new_ids)
    print(f"[sat]   {total:,} tokens, {opps:,} opportunities")

    results = []

    eval_targets: list[tuple[str, Path | None]] = []
    if args.include_baseline:
        eval_targets.append(("zero-shot", None))
    for label, path in zip(args.snap_labels, args.snaps, strict=True):
        eval_targets.append((label, path))

    for label, snap_path in eval_targets:
        print(f"\n[sat] === {label} ===")
        # Restore or overlay
        if snap_path is None:
            with torch.no_grad():
                in_emb.weight.data.copy_(orig_embed)
        else:
            snap = torch.load(snap_path, map_location=device)
            new_e = snap["embed.weight"].to(device=device, dtype=torch.bfloat16)
            assert new_e.shape == in_emb.weight.shape
            with torch.no_grad():
                in_emb.weight.data.copy_(new_e)
            # Re-assert tying (in-place copy preserves storage, so ptr unchanged)
            out_emb = model.get_output_embeddings()
            if out_emb is not None and out_emb.weight.data_ptr() != in_emb.weight.data_ptr():
                out_emb.weight = in_emb.weight

        tally = measure_emission_rate(
            model,
            sequences=sequences,
            new_token_ids=new_ids,
            decomp_first_map=decomp,
            k_values=(1, 2, 5),
            max_seq_len=args.seq_len,
            batch_size=args.batch_size,
            device=device,
            log_every=2000,
        )
        results.append({"label": label, "tally": tally.to_dict()})
        print(f"[sat] {label}: "
              f"r1={tally.rate(1):.3f} r2={tally.rate(2):.3f} r5={tally.rate(5):.3f}")

    # Report
    lines = [
        f"# Calibration saturation curve — {args.out_tag}\n",
        f"- base model: `{args.base.name}`",
        f"- held-out docs: {len(texts):,}, total tokens: {total:,}, opportunities: {opps:,}",
        "",
        "| label | rate@1 | rate@2 | rate@5 | hits@1 | misses@1 | div@1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        t = r["tally"]
        # to_dict preserves int keys in-process; coerce for both safe access
        rate = {int(k): v for k, v in t["rate"].items()}
        hits = {int(k): v for k, v in t["hits"].items()}
        misses = {int(k): v for k, v in t["misses"].items()}
        div = {int(k): v for k, v in t["divergences"].items()}
        lines.append(
            f"| {r['label']} "
            f"| **{rate[1]:.3f}** "
            f"| {rate[2]:.3f} "
            f"| {rate[5]:.3f} "
            f"| {hits[1]:,} "
            f"| {misses[1]:,} "
            f"| {div[1]:,} |"
        )
    out_md = REPORTS / f"11_{args.out_tag}.md"
    out_json = REPORTS / f"11_{args.out_tag}.json"
    out_md.write_text("\n".join(lines))
    out_json.write_text(json.dumps({
        "base": str(args.base),
        "n_docs": len(texts),
        "results": results,
    }, indent=2))
    print(f"\n[sat] -> {out_md}")


if __name__ == "__main__":
    main()
