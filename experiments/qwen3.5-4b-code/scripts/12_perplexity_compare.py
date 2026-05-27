"""Phase 8a — perplexity head-to-head across the four pipeline stages.

Each model is evaluated on the SAME held-out CODE corpus but tokenized
with its OWN tokenizer. Two quantities reported:

  PPL_self  : exp(mean cross-entropy / target-token) — comparable across
              models only loosely, since different tokenizers segment
              text into different units (a token's "share" of information
              varies). Useful as a sanity check that calibration didn't
              destroy the model's basic prediction quality.

  bits_per_char : (sum cross_entropy_nats) * log2(e) / total_chars
              The tokenization-invariant metric: how many bits the model
              needs per character of the original text. This is what
              you'd compare honestly across tokenizer changes.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, IterableDataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from tokopt.corpus import iter_jsonl_text

EXP_ROOT = Path("/data/tokopt/experiments/qwen3.5-4b-code")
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


@torch.no_grad()
def evaluate_one(model_path: Path, texts: list[str], total_chars: int,
                 seq_len: int, batch_size: int, device: str, label: str) -> dict:
    print(f"\n[ppl] === {label}: {model_path} ===")
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, device_map=device)
    model.eval()
    tok = AutoTokenizer.from_pretrained(model_path)
    print(f"[ppl] loaded in {time.time()-t0:.1f}s, vocab={model.get_input_embeddings().weight.shape[0]:,}")

    # Tokenize all docs once
    sequences: list[list[int]] = []
    for t in texts:
        sequences.append(tok.encode(t, add_special_tokens=False))
    total_tokens = sum(len(s) for s in sequences)
    print(f"[ppl]   {total_tokens:,} tokens for {len(texts)} docs")

    # Build chunks
    eos = tok.eos_token_id
    buf: list[int] = []
    chunks: list[list[int]] = []
    for s in sequences:
        buf.extend(s)
        if eos is not None:
            buf.append(eos)
        while len(buf) >= seq_len:
            chunks.append(buf[:seq_len])
            buf = buf[seq_len:]
    if buf:
        chunks.append(buf + [eos] * (seq_len - len(buf)) if eos is not None else buf)  # last pad
    print(f"[ppl]   {len(chunks)} chunks of {seq_len}")

    # Evaluate
    total_loss_nats = 0.0
    total_target_tokens = 0
    t0 = time.time()
    for bs in range(0, len(chunks), batch_size):
        batch = chunks[bs : bs + batch_size]
        T = max(len(c) for c in batch)
        ids = torch.zeros(len(batch), T, dtype=torch.long, device=device)
        mask = torch.zeros(len(batch), T, dtype=torch.long, device=device)
        for b, c in enumerate(batch):
            ids[b, : len(c)] = torch.tensor(c, dtype=torch.long, device=device)
            mask[b, : len(c)] = 1
        # Use labels=input_ids; CE is auto-shifted. Mask padding via ignore_index.
        labels = ids.clone()
        labels[mask == 0] = -100
        out = model(input_ids=ids, attention_mask=mask, labels=labels)
        # out.loss is mean over non-ignored target positions (T-1 shifted).
        n_target = (labels[:, 1:] != -100).sum().item()
        total_loss_nats += out.loss.item() * n_target
        total_target_tokens += n_target

    mean_loss = total_loss_nats / total_target_tokens
    ppl_self = math.exp(mean_loss)
    bpc = (total_loss_nats * math.log2(math.e)) / total_chars
    print(f"[ppl] {label}: PPL_self={ppl_self:.3f}  bits/char={bpc:.4f}")
    print(f"[ppl]   loss-nats={total_loss_nats:.1f}, target-tokens={total_target_tokens:,}, "
          f"chars={total_chars:,}, eval time={time.time()-t0:.1f}s")

    del model
    torch.cuda.empty_cache()
    return {
        "label": label,
        "model_path": str(model_path),
        "ppl_self": ppl_self,
        "bits_per_char": bpc,
        "total_target_tokens": total_target_tokens,
        "total_chars": total_chars,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-docs", type=int, default=500)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=4)
    args = ap.parse_args()

    gpu = _pick_free_gpu()
    device = f"cuda:{gpu}"

    print(f"[ppl] loading {args.n_docs} held-out docs...")
    texts = list(iter_jsonl_text(HELDOUT))[: args.n_docs]
    total_chars = sum(len(t) for t in texts)
    print(f"[ppl]   {len(texts)} docs, {total_chars:,} chars total")

    targets = [
        ("baseline",   "Qwen/Qwen3.5-4B"),
        ("pruned",     EXP_ROOT / "checkpoints" / "pruned"),
        ("ext_zero",   EXP_ROOT / "checkpoints" / "ext10k-mergetree"),
        ("ext_cal75",  None),  # special: overlay step75 onto ext_zero
    ]

    results = []
    for label, p in targets:
        if label == "ext_cal75":
            # Special case: load ext_zero, overlay embed from cal100/step00075
            print(f"\n[ppl] === ext_cal75: overlaying step75 embed onto ext10k-mergetree ===")
            t0 = time.time()
            model = AutoModelForCausalLM.from_pretrained(
                EXP_ROOT / "checkpoints" / "ext10k-mergetree",
                dtype=torch.bfloat16, device_map=device,
            )
            model.eval()
            snap = torch.load(
                EXP_ROOT / "checkpoints" / "ext10k-mergetree-cal100" / "step00075" / "embed.pt",
                map_location=device,
            )
            new_e = snap["embed.weight"].to(device=device, dtype=torch.bfloat16)
            with torch.no_grad():
                in_emb = model.get_input_embeddings()
                in_emb.weight.data.copy_(new_e)
            tok = AutoTokenizer.from_pretrained(EXP_ROOT / "checkpoints" / "ext10k-mergetree")
            print(f"[ppl] loaded+overlaid in {time.time()-t0:.1f}s")

            # inline-evaluate to avoid having to refactor evaluate_one
            sequences = [tok.encode(t, add_special_tokens=False) for t in texts]
            total_tokens = sum(len(s) for s in sequences)
            eos = tok.eos_token_id
            buf, chunks = [], []
            for s in sequences:
                buf.extend(s)
                if eos is not None:
                    buf.append(eos)
                while len(buf) >= args.seq_len:
                    chunks.append(buf[:args.seq_len])
                    buf = buf[args.seq_len:]
            total_loss_nats = 0.0
            total_target_tokens = 0
            for bs in range(0, len(chunks), args.batch_size):
                batch = chunks[bs : bs + args.batch_size]
                T = max(len(c) for c in batch)
                ids = torch.zeros(len(batch), T, dtype=torch.long, device=device)
                mask = torch.zeros(len(batch), T, dtype=torch.long, device=device)
                for b, c in enumerate(batch):
                    ids[b, : len(c)] = torch.tensor(c, dtype=torch.long, device=device)
                    mask[b, : len(c)] = 1
                labels = ids.clone()
                labels[mask == 0] = -100
                with torch.no_grad():
                    out = model(input_ids=ids, attention_mask=mask, labels=labels)
                n_target = (labels[:, 1:] != -100).sum().item()
                total_loss_nats += out.loss.item() * n_target
                total_target_tokens += n_target
            mean_loss = total_loss_nats / total_target_tokens
            ppl_self = math.exp(mean_loss)
            bpc = (total_loss_nats * math.log2(math.e)) / total_chars
            print(f"[ppl] ext_cal75: PPL_self={ppl_self:.3f}  bits/char={bpc:.4f}")
            results.append({
                "label": "ext_cal75",
                "model_path": "ext10k-mergetree + cal100/step00075/embed",
                "ppl_self": ppl_self,
                "bits_per_char": bpc,
                "total_target_tokens": total_target_tokens,
                "total_chars": total_chars,
            })
            del model
            torch.cuda.empty_cache()
        else:
            r = evaluate_one(p, texts, total_chars, args.seq_len, args.batch_size, device, label)
            results.append(r)

    # Report
    lines = [
        "# Phase 8a — Perplexity head-to-head\n",
        f"- held-out docs: {len(texts):,}, total chars: {total_chars:,}",
        "- bits/char is the tokenization-invariant metric — comparable across models.",
        "- PPL_self is comparable only within same tokenizer.",
        "",
        "| label | tokens | PPL_self | bits/char |",
        "|---|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| {r['label']} | {r['total_target_tokens']:,} "
            f"| **{r['ppl_self']:.3f}** | **{r['bits_per_char']:.4f}** |"
        )
    lines += ["", "## Comparison\n"]
    if len(results) >= 2:
        base = results[0]
        for r in results[1:]:
            d_bpc = r["bits_per_char"] - base["bits_per_char"]
            tok_compression = 1.0 - r["total_target_tokens"] / base["total_target_tokens"]
            lines.append(
                f"- **{r['label']}** vs {base['label']}: "
                f"Δbits/char = {d_bpc:+.4f}, "
                f"token-stream reduction = {tok_compression:+.2%}"
            )
    out_md = REPORTS / "12_perplexity.md"
    out_md.write_text("\n".join(lines))
    (REPORTS / "12_perplexity.json").write_text(json.dumps({"results": results}, indent=2))
    print(f"\n[ppl] -> {out_md}")


if __name__ == "__main__":
    main()
