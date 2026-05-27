"""Phase 6 — calibrate the extended (merge-tree-init) model.

Frozen transformer body, ONLY the input embedding (which is tied to the
LM head) trains. Standard causal LM loss on the calibration split,
tokenized with the extended tokenizer so the new tokens appear in training
sequences.

Checkpoint per epoch under checkpoints/ext10k-mergetree-calN/.
After each epoch, optionally re-measure emission rate on a small slice.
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
SRC_CKPT = EXP_ROOT / "checkpoints" / "ext10k-mergetree"
CALIB_JSONL = Path("/data/tokopt/data/code-corpus/calibration.jsonl")
HELDOUT_JSONL = Path("/data/tokopt/data/code-corpus/heldout.jsonl")
LOGS = EXP_ROOT / "logs"
REPORTS = EXP_ROOT / "reports"


def _pick_free_gpu(min_gb: float = 18.0) -> int:
    n = torch.cuda.device_count()
    best, best_free = -1, 0
    for i in range(n):
        free, _ = torch.cuda.mem_get_info(i)
        if free > best_free:
            best_free, best = free, i
    if best_free / 1e9 < min_gb:
        raise SystemExit(f"need ~{min_gb}GB free; best is GPU {best} ({best_free/1e9:.1f}GB)")
    return best


class CalibrationDataset(IterableDataset):
    """Streams calibration docs tokenized to fixed-length chunks."""

    def __init__(self, jsonl: Path, tokenizer, seq_len: int, max_docs: int | None = None):
        self.jsonl = jsonl
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.max_docs = max_docs

    def __iter__(self):
        buf: list[int] = []
        eos = self.tokenizer.eos_token_id
        for n, text in enumerate(iter_jsonl_text(self.jsonl)):
            if self.max_docs is not None and n >= self.max_docs:
                break
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            buf.extend(ids)
            if eos is not None:
                buf.append(eos)
            while len(buf) >= self.seq_len:
                chunk = buf[: self.seq_len]
                buf = buf[self.seq_len :]
                yield torch.tensor(chunk, dtype=torch.long)


def _collate(batch: list[torch.Tensor]) -> dict[str, torch.Tensor]:
    """transformers' causal-LM head shifts `labels` internally (label[t+1]
    becomes the target for position t). Pass input_ids and labels as the
    SAME tensor; do NOT pre-shift here."""
    stacked = torch.stack(batch, dim=0)
    return {"input_ids": stacked, "labels": stacked}


def _freeze_all_except_embed(model) -> tuple[int, int]:
    """Freeze every parameter, then unfreeze the input embedding (which is
    tied to the LM head). Returns (n_total, n_trainable)."""
    in_emb = model.get_input_embeddings()
    n_total = 0
    n_trainable = 0
    for name, p in model.named_parameters():
        p.requires_grad = False
        n_total += p.numel()
    in_emb.weight.requires_grad = True
    n_trainable = in_emb.weight.numel()
    return n_total, n_trainable


@torch.no_grad()
def _eval_perplexity(model, dataloader, device, max_batches: int = 50) -> float:
    """Compute average loss over up to `max_batches`; return exp(loss) = PPL."""
    model.eval()
    losses = []
    for i, batch in enumerate(dataloader):
        if i >= max_batches:
            break
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        out = model(input_ids=input_ids, labels=labels)
        losses.append(out.loss.item())
    model.train()
    if not losses:
        return float("nan")
    return math.exp(sum(losses) / len(losses))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--max-docs", type=int, default=None,
                    help="cap training docs (default: full calibration split)")
    ap.add_argument("--max-steps", type=int, default=None,
                    help="stop after N optimizer steps (overrides epochs)")
    ap.add_argument("--max-eval-batches", type=int, default=50)
    ap.add_argument("--ckpt-every", type=int, default=0,
                    help="save embed.pt every N optimizer steps (0 = off)")
    ap.add_argument("--out-tag", type=str, default="cal1")
    ap.add_argument("--src", type=Path, default=SRC_CKPT)
    args = ap.parse_args()

    out_ckpt = EXP_ROOT / "checkpoints" / f"{args.src.name}-{args.out_tag}"
    out_ckpt.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    log_path = LOGS / f"{out_ckpt.name}.jsonl"
    log_f = log_path.open("w")

    gpu = _pick_free_gpu()
    device = f"cuda:{gpu}"
    print(f"[cal] GPU {gpu}, lr={args.lr}, bs={args.batch_size}x{args.grad_accum}, "
          f"seq={args.seq_len}, epochs={args.epochs}, src={args.src.name}, out={out_ckpt.name}")

    print("[cal] loading model...")
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(args.src, dtype=torch.bfloat16, device_map=device)
    print(f"[cal] loaded in {time.time()-t0:.1f}s")

    n_total, n_trainable = _freeze_all_except_embed(model)
    print(f"[cal] params total={n_total:,}, trainable={n_trainable:,} "
          f"({100*n_trainable/n_total:.2f}%)")

    # Gradient checkpointing: trade compute for memory. With a frozen body but
    # gradients flowing back to embed, full activation memory is wasteful;
    # checkpointing recomputes them on the backward pass.
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        # Embedding gradient still needs to flow; mark input embed appropriately.
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        print("[cal] gradient checkpointing enabled")

    tokenizer = AutoTokenizer.from_pretrained(args.src)

    train_ds = CalibrationDataset(CALIB_JSONL, tokenizer, args.seq_len, max_docs=args.max_docs)
    eval_ds = CalibrationDataset(HELDOUT_JSONL, tokenizer, args.seq_len, max_docs=200)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, collate_fn=_collate)
    eval_loader = DataLoader(eval_ds, batch_size=args.batch_size, collate_fn=_collate)

    # AdamW on the single trainable parameter; fp32 master copy via optimizer.
    optim = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01,
    )

    # Baseline perplexity (before any training)
    print("[cal] baseline perplexity on held-out...")
    base_ppl = _eval_perplexity(model, eval_loader, device, args.max_eval_batches)
    print(f"[cal] baseline PPL: {base_ppl:.3f}")
    log_f.write(json.dumps({"event": "baseline", "ppl": base_ppl}) + "\n")
    log_f.flush()

    model.train()
    step = 0
    micro_step = 0
    accum_loss = 0.0
    last_log = time.time()
    t_epoch_start = time.time()

    for epoch in range(args.epochs):
        print(f"\n[cal] === epoch {epoch+1}/{args.epochs} ===")
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            out = model(input_ids=input_ids, labels=labels)
            loss = out.loss / args.grad_accum
            loss.backward()
            accum_loss += out.loss.item()
            micro_step += 1
            if micro_step % args.grad_accum == 0:
                # Optional: clip grad norm
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0
                )
                optim.step()
                optim.zero_grad(set_to_none=True)
                step += 1
                if step % 5 == 0:
                    now = time.time()
                    rate = (now - last_log) / 5 if step > 5 else float("nan")
                    avg_loss = accum_loss / args.grad_accum
                    print(f"[cal] step={step} epoch={epoch+1} loss={avg_loss:.4f} "
                          f"sec/step={rate:.2f}")
                    log_f.write(json.dumps({
                        "event": "step", "step": step, "epoch": epoch+1,
                        "loss": avg_loss, "lr": args.lr,
                    }) + "\n")
                    log_f.flush()
                    last_log = now
                if args.ckpt_every and step % args.ckpt_every == 0:
                    snap_dir = out_ckpt / f"step{step:05d}"
                    snap_dir.mkdir(exist_ok=True)
                    torch.save(
                        {"embed.weight": model.get_input_embeddings().weight.detach().cpu()},
                        snap_dir / "embed.pt",
                    )
                    print(f"[cal] checkpoint -> {snap_dir}")
                accum_loss = 0.0
                if args.max_steps and step >= args.max_steps:
                    print(f"[cal] hit max_steps={args.max_steps}, stopping")
                    break
        if args.max_steps and step >= args.max_steps:
            break
        print(f"[cal] epoch {epoch+1} done in {(time.time()-t_epoch_start)/60:.1f}min")

        # End-of-epoch: evaluate + checkpoint
        ppl = _eval_perplexity(model, eval_loader, device, args.max_eval_batches)
        print(f"[cal] epoch {epoch+1} held-out PPL: {ppl:.3f}")
        ep_dir = out_ckpt / f"epoch{epoch+1}"
        ep_dir.mkdir(exist_ok=True)
        # Save just the embedding tensor (cheap, ~456MB in bf16) for ablation reuse
        torch.save(
            {"embed.weight": model.get_input_embeddings().weight.detach().cpu()},
            ep_dir / "embed.pt",
        )
        log_f.write(json.dumps({
            "event": "epoch_end", "epoch": epoch+1,
            "ppl": ppl, "embed_only_saved": True,
        }) + "\n")
        log_f.flush()
        t_epoch_start = time.time()

    # Final full model save
    print(f"\n[cal] saving final model to {out_ckpt}/final/")
    final_dir = out_ckpt / "final"
    final_dir.mkdir(exist_ok=True)
    model.save_pretrained(final_dir, safe_serialization=True)
    # Copy tokenizer alongside
    import shutil
    for f in args.src.glob("*"):
        if f.suffix in (".json", ".jinja"):
            shutil.copy(f, final_dir / f.name)
    log_f.write(json.dumps({"event": "final_saved", "path": str(final_dir)}) + "\n")
    log_f.close()
    print(f"[cal] done. log: {log_path}")


if __name__ == "__main__":
    main()
