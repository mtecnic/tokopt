"""Diagnostic: which new tokens hit at @1 without calibration?

Re-runs a portion of the Phase 5 setup but logs the specific (token, context)
of every @1 hit. The 49 winning argmax cases out of 11,290 opportunities
are informative — they hint at where the framework is already working and
where calibration has the most ground to cover.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from tokopt.corpus import iter_jsonl_text
from tokopt.emission import build_decomp_first_map

EXP_ROOT = Path("/data/tokopt/experiments/qwen3.5-4b-code")
EXT_CKPT = EXP_ROOT / "checkpoints" / "ext10k-mergetree"
PRUNED_TOK_DIR = EXP_ROOT / "tokenizers" / "pruned"
REPORTS = EXP_ROOT / "reports"
HELDOUT = Path("/data/tokopt/data/code-corpus/heldout.jsonl")

N_DOCS = 500
MAX_SEQ_LEN = 2048
BATCH_SIZE = 4


def _pick_free_gpu(min_gb: float = 9.0) -> int:
    n = torch.cuda.device_count()
    best, best_free = -1, 0
    for i in range(n):
        free, _ = torch.cuda.mem_get_info(i)
        if free > best_free:
            best_free = free
            best = i
    if best_free / 1e9 < min_gb:
        raise SystemExit(f"No GPU with {min_gb} GB free")
    return best


def main() -> None:
    gpu = _pick_free_gpu()
    device = f"cuda:{gpu}"

    model = AutoModelForCausalLM.from_pretrained(EXT_CKPT, dtype=torch.bfloat16, device_map=device)
    model.eval()
    ext_tok = AutoTokenizer.from_pretrained(EXT_CKPT)
    pre_tok = AutoTokenizer.from_pretrained(PRUNED_TOK_DIR)

    new_merges = json.loads((EXT_CKPT / "new_merges.json").read_text())
    n_new = len(new_merges)
    pruned_raw = json.loads((PRUNED_TOK_DIR / "tokenizer.json").read_text())
    n_ord = max(int(v) for v in pruned_raw["model"]["vocab"].values()) + 1
    new_token_ids = set(range(n_ord, n_ord + n_new))
    print(f"[inspect] new token id range: [{n_ord}, {n_ord + n_new})")

    decomp_map = build_decomp_first_map(
        new_token_ids=new_token_ids,
        post_tokenizer=ext_tok,
        pre_tokenizer=pre_tok,
    )

    texts = list(iter_jsonl_text(HELDOUT))[:N_DOCS]
    sequences = [ext_tok.encode(t, add_special_tokens=False) for t in texts]
    print(f"[inspect] {sum(len(s) for s in sequences):,} tokens, "
          f"{sum(1 for s in sequences for t in s if t in new_token_ids):,} opportunities")

    # Per-token hit/total counter
    hits_per_token: Counter[int] = Counter()
    total_per_token: Counter[int] = Counter()
    sample_hit_records: list[dict] = []

    chunks: list[list[int]] = []
    for seq in sequences:
        for i in range(0, len(seq), MAX_SEQ_LEN):
            chunks.append(seq[i : i + MAX_SEQ_LEN])

    for bs in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[bs : bs + BATCH_SIZE]
        T = max(len(c) for c in batch)
        ids = torch.zeros(len(batch), T, dtype=torch.long, device=device)
        mask = torch.zeros(len(batch), T, dtype=torch.long, device=device)
        for b, c in enumerate(batch):
            ids[b, : len(c)] = torch.tensor(c, dtype=torch.long, device=device)
            mask[b, : len(c)] = 1

        with torch.no_grad():
            logits = model(input_ids=ids, attention_mask=mask).logits

        for b, chunk in enumerate(batch):
            for p in range(1, len(chunk)):
                tid = chunk[p]
                if tid in new_token_ids:
                    total_per_token[tid] += 1
                    argmax = int(logits[b, p - 1].argmax())
                    if argmax == tid:
                        hits_per_token[tid] += 1
                        if len(sample_hit_records) < 60:
                            prefix_ids = chunk[max(0, p - 8) : p]
                            sample_hit_records.append({
                                "new_token_id": tid,
                                "new_token_text": ext_tok.decode([tid]),
                                "prefix_tail_decoded": ext_tok.decode(prefix_ids),
                            })

    total_hits = sum(hits_per_token.values())
    total_opps = sum(total_per_token.values())
    print(f"\n[inspect] total opportunities: {total_opps:,}")
    print(f"[inspect] total @1 hits: {total_hits}")
    print(f"[inspect] distinct tokens with at least one hit: {len(hits_per_token)}")
    print()

    print("[inspect] top tokens by hit count (hits / total / hit_rate / text):")
    for tid, hits in hits_per_token.most_common(30):
        total = total_per_token[tid]
        text = ext_tok.decode([tid])
        print(f"  id={tid:>6}  hits={hits:>3}  total={total:>5}  "
              f"rate={hits/total:.2%}  text={text!r}")

    print()
    print("[inspect] sample hit contexts (first 30):")
    for rec in sample_hit_records[:30]:
        print(f"  [{rec['new_token_id']}] "
              f"text={rec['new_token_text']!r:<25}  "
              f"prefix={rec['prefix_tail_decoded']!r}")

    out = {
        "total_opportunities": total_opps,
        "total_hits_at_1": total_hits,
        "distinct_hit_tokens": len(hits_per_token),
        "per_token": [
            {"id": tid, "hits": hits, "total": total_per_token[tid],
             "text": ext_tok.decode([tid])}
            for tid, hits in hits_per_token.most_common()
        ],
        "sample_hit_records": sample_hit_records,
    }
    (REPORTS / "08b_hit_inspection.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\n[inspect] wrote {REPORTS / '08b_hit_inspection.json'}")


if __name__ == "__main__":
    main()
