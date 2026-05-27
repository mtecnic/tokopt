"""Run both the harness API and the direct argmax check on identical
batches in the same process. Disagreement between them = code bug; agreement
= the earlier 49-vs-0 split was non-determinism between separate runs.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from tokopt.corpus import iter_jsonl_text
from tokopt.emission import (
    Opportunity,
    EmissionTally,
    build_decomp_first_map,
    find_opportunities,
    tally_argmax,
)

EXP_ROOT = Path("/data/tokopt/experiments/qwen3.5-4b-code")
EXT_CKPT = EXP_ROOT / "checkpoints" / "ext10k-mergetree"
PRUNED_TOK_DIR = EXP_ROOT / "tokenizers" / "pruned"
HELDOUT = Path("/data/tokopt/data/code-corpus/heldout.jsonl")

N_DOCS = 200            # smaller, faster
MAX_SEQ_LEN = 2048
BATCH_SIZE = 4


def _pick_free_gpu():
    n = torch.cuda.device_count()
    best, best_free = -1, 0
    for i in range(n):
        free, _ = torch.cuda.mem_get_info(i)
        if free > best_free:
            best_free, best = free, i
    return best


def main():
    torch.use_deterministic_algorithms(False)  # default; just being explicit
    gpu = _pick_free_gpu()
    device = f"cuda:{gpu}"
    print(f"using GPU {gpu}")

    model = AutoModelForCausalLM.from_pretrained(EXT_CKPT, dtype=torch.bfloat16, device_map=device)
    model.eval()
    ext_tok = AutoTokenizer.from_pretrained(EXT_CKPT)
    pre_tok = AutoTokenizer.from_pretrained(PRUNED_TOK_DIR)

    new_merges = json.loads((EXT_CKPT / "new_merges.json").read_text())
    pruned_raw = json.loads((PRUNED_TOK_DIR / "tokenizer.json").read_text())
    n_ord = max(int(v) for v in pruned_raw["model"]["vocab"].values()) + 1
    new_token_ids = set(range(n_ord, n_ord + len(new_merges)))
    decomp_map = build_decomp_first_map(
        new_token_ids=new_token_ids,
        post_tokenizer=ext_tok,
        pre_tokenizer=pre_tok,
    )

    texts = list(iter_jsonl_text(HELDOUT))[:N_DOCS]
    sequences = [ext_tok.encode(t, add_special_tokens=False) for t in texts]

    # Same chunking as both paths
    chunks: list[list[int]] = []
    for seq in sequences:
        for i in range(0, len(seq), MAX_SEQ_LEN):
            chunks.append(seq[i : i + MAX_SEQ_LEN])

    tally_harness = EmissionTally(k_values=(1, 2, 5))
    manual_hits_at_1 = 0
    manual_opps = 0
    disagreements = 0
    sample_disagree = []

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
            plan = find_opportunities(
                chunk,
                new_token_ids=new_token_ids,
                decomp_first_map=decomp_map,
            )
            for p, decomp_id in zip(plan.new_token_positions, plan.decomp_first_ids, strict=True):
                pred = logits[b, p - 1]
                top_ids = pred.topk(5).indices.tolist()
                opp = Opportunity(
                    prefix_ids=chunk[:p],
                    new_token_id=chunk[p],
                    decomp_first_id=decomp_id,
                )
                tally_argmax(top_k_ids=top_ids, opportunity=opp, tally=tally_harness)

                # Manual path
                manual_opps += 1
                manual_argmax = int(pred.argmax().item())
                topk_argmax = top_ids[0]
                if manual_argmax != topk_argmax:
                    disagreements += 1
                    if len(sample_disagree) < 5:
                        sample_disagree.append({
                            "manual_argmax": manual_argmax,
                            "topk_argmax": topk_argmax,
                            "new_token_id": chunk[p],
                            "decomp_first_id": decomp_id,
                        })
                if manual_argmax == chunk[p]:
                    manual_hits_at_1 += 1

    print(f"\nharness opps={tally_harness.opportunities}, hits@1={tally_harness.hits[1]}")
    print(f"manual  opps={manual_opps}, hits@1={manual_hits_at_1}")
    print(f"top-k vs argmax disagreements: {disagreements}")
    if sample_disagree:
        print("sample disagreements:")
        for d in sample_disagree:
            print(" ", d)

    assert tally_harness.opportunities == manual_opps, "opp counts differ — harness vs manual"
    if tally_harness.hits[1] == manual_hits_at_1:
        print("\nCONCLUSION: harness and manual agree in-process.")
        print("Earlier 49 vs 0 was non-determinism between separate runs of the model load.")
    else:
        print("\nCONCLUSION: harness and manual disagree IN PROCESS — there's a code bug.")


if __name__ == "__main__":
    main()
