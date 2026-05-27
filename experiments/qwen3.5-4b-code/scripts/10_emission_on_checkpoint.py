"""Measure emission rate@1/@2/@5 on any extended-model checkpoint.

Usage:
  python 10_emission_on_checkpoint.py --src checkpoints/ext10k-mergetree-smoketest/final
  python 10_emission_on_checkpoint.py --src checkpoints/ext10k-mergetree-cal1/final --n-docs 500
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
    write_emission_report,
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
        raise SystemExit(f"need {min_gb}GB free; best is GPU {best} ({best_free/1e9:.1f}GB)")
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True, help="path to model checkpoint")
    ap.add_argument("--embed-overlay", type=Path, default=None,
                    help="optional embed.pt file to overlay on src's embedding (and tied LM head)")
    ap.add_argument("--n-docs", type=int, default=500)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--report-tag", type=str, default=None)
    args = ap.parse_args()

    tag = args.report_tag or args.src.name
    gpu = _pick_free_gpu()
    device = f"cuda:{gpu}"

    model = AutoModelForCausalLM.from_pretrained(args.src, dtype=torch.bfloat16, device_map=device)
    model.eval()
    ext_tok = AutoTokenizer.from_pretrained(args.src)
    pre_tok = AutoTokenizer.from_pretrained(PRUNED_TOK_DIR)

    if args.embed_overlay is not None:
        print(f"[em-on-ckpt] overlaying embed from {args.embed_overlay}")
        snap = torch.load(args.embed_overlay, map_location=device)
        new_embed = snap["embed.weight"].to(device=device, dtype=torch.bfloat16)
        with torch.no_grad():
            in_emb = model.get_input_embeddings()
            assert in_emb.weight.shape == new_embed.shape, (
                f"shape mismatch: model={in_emb.weight.shape} overlay={new_embed.shape}"
            )
            in_emb.weight.data.copy_(new_embed)
            # Re-assert tying (in-place copy preserves the shared storage)
            out_emb = model.get_output_embeddings()
            if out_emb is not None and out_emb.weight.data_ptr() != in_emb.weight.data_ptr():
                out_emb.weight = in_emb.weight

    new_merges = json.loads((EXT_TOK / "new_merges.json").read_text())
    pruned_raw = json.loads((PRUNED_TOK_DIR / "tokenizer.json").read_text())
    n_ord = max(int(v) for v in pruned_raw["model"]["vocab"].values()) + 1
    new_ids = set(range(n_ord, n_ord + len(new_merges)))
    decomp = build_decomp_first_map(
        new_token_ids=new_ids, post_tokenizer=ext_tok, pre_tokenizer=pre_tok,
    )

    texts = list(iter_jsonl_text(HELDOUT))[: args.n_docs]
    sequences = [ext_tok.encode(t, add_special_tokens=False) for t in texts]
    total_tokens = sum(len(s) for s in sequences)
    opps = sum(1 for s in sequences for t in s if t in new_ids)
    print(f"[em-on-ckpt] {tag}: {total_tokens:,} tokens, {opps:,} opportunities")

    tally = measure_emission_rate(
        model,
        sequences=sequences,
        new_token_ids=new_ids,
        decomp_first_map=decomp,
        k_values=(1, 2, 5),
        max_seq_len=args.seq_len,
        batch_size=args.batch_size,
        device=device,
        log_every=1000,
    )

    print(f"\n[em-on-ckpt] {tag}:")
    for k in tally.k_values:
        print(f"  rate@{k} = {tally.rate(k):.3f}  "
              f"(hits={tally.hits[k]:,} misses={tally.misses[k]:,} div={tally.divergences[k]:,})")

    extra = {
        "src": str(args.src),
        "n_docs": len(texts),
        "total_tokens": total_tokens,
        "opportunities": opps,
    }
    out_md = REPORTS / f"10_emission_{tag}.md"
    out_json = REPORTS / f"10_emission_{tag}.json"
    write_emission_report(
        out_md,
        title=f"Emission rate — {tag}",
        tally=tally,
        n_sequences=len(sequences),
        extra=extra,
    )
    out_json.write_text(json.dumps({"tally": tally.to_dict(), "extra": extra}, indent=2))
    print(f"[em-on-ckpt] -> {out_md}")


if __name__ == "__main__":
    main()
