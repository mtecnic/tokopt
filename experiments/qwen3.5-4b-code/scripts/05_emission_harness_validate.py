"""Phase 3 validation — synthetic-truth check of the emission rate harness.

Strategy: take a few HIGH-FREQUENCY token ids from the pruned vocabulary,
mark them as if they were "new" extension tokens, and run the harness on
held-out code text. Because these tokens are tokens the model was actually
trained to emit, the emission rate should be near 1.0. If it's not, the
harness is broken.

This validates harness *mechanics* before Phase 4 produces real new tokens.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from tokopt.corpus import iter_jsonl_text
from tokopt.emission import (
    measure_emission_rate,
    write_emission_report,
)

EXP_ROOT = Path("/data/tokopt/experiments/qwen3.5-4b-code")
MODEL_DIR = EXP_ROOT / "checkpoints" / "pruned"
REPORTS = EXP_ROOT / "reports"
HELDOUT = Path("/data/tokopt/data/code-corpus/heldout.jsonl")

N_HELDOUT_DOCS = 50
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
        raise SystemExit(f"No GPU with {min_gb} GB free; best is GPU {best} ({best_free/1e9:.1f} GB)")
    return best


def main() -> None:
    gpu = _pick_free_gpu()
    device = f"cuda:{gpu}"
    print(f"[emission-validate] using GPU {gpu}")

    print(f"[emission-validate] loading model from {MODEL_DIR}")
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16, device_map=device)
    model.eval()
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    vocab = tok.get_vocab()
    inv_vocab = {v: k for k, v in vocab.items()}

    # --- Pick "synthetic new tokens" — high-frequency code tokens ---
    # We require text-decodable tokens (not byte-fallback singletons) that
    # appear frequently in code.
    candidate_texts = [
        " return", " print", " def", " self", " None", " import", " for",
        " if", " in", " range", "    ", "()", "():", "()\n",
    ]
    synthetic_new: dict[int, int] = {}  # new_id -> decomp_first_id
    for txt in candidate_texts:
        ids = tok.encode(txt, add_special_tokens=False)
        if len(ids) == 1:
            tid = ids[0]
            # decomp first id: tokenize the same text with the SAME tokenizer
            # but excluding this token. Since this isn't a real extension we
            # can't actually remove it from the tokenizer, so we approximate
            # by using a per-character fallback: encode the text without
            # this specific token (which would require a different tokenizer).
            # For validation, the decomp_first_id will be set to a likely byte
            # of the text — but it doesn't matter for the rate@1 check, since
            # we expect the model to argmax to the new token itself (hit).
            synthetic_new[tid] = tok.encode(txt[:1], add_special_tokens=False)[0]
    print(f"[emission-validate] synthetic 'new' token ids: {len(synthetic_new)}")
    for tid, dfid in synthetic_new.items():
        print(f"  id={tid}  text={inv_vocab[tid]!r}  decomp_first={dfid}")

    new_token_ids = set(synthetic_new.keys())
    decomp_map = dict(synthetic_new)

    # --- Load held-out code text ---
    texts = list(iter_jsonl_text(HELDOUT))[:N_HELDOUT_DOCS]
    print(f"[emission-validate] tokenizing {len(texts)} heldout docs...")
    sequences = [tok.encode(t, add_special_tokens=False) for t in texts]
    total_len = sum(len(s) for s in sequences)
    n_opps = sum(1 for s in sequences for t in s if t in new_token_ids)
    print(f"[emission-validate] total tokens: {total_len:,}, synthetic opportunities: {n_opps:,}")

    if n_opps == 0:
        raise SystemExit("No opportunities found — pick more common candidate texts")

    # --- Run the harness ---
    print("[emission-validate] running harness...")
    tally = measure_emission_rate(
        model,
        sequences=sequences,
        new_token_ids=new_token_ids,
        decomp_first_map=decomp_map,
        k_values=(1, 2, 5),
        max_seq_len=MAX_SEQ_LEN,
        batch_size=BATCH_SIZE,
        device=device,
        log_every=200,
    )

    # --- Report ---
    print("\n[emission-validate] result:")
    for k in tally.k_values:
        print(f"  rate@{k} = {tally.rate(k):.3f}  (hits={tally.hits[k]:,} misses={tally.misses[k]:,} div={tally.divergences[k]:,})")

    extra = {
        "synthetic_new_tokens": len(synthetic_new),
        "candidate_texts": ", ".join(repr(t) for t in candidate_texts if tok.encode(t, add_special_tokens=False).__len__() == 1),
        "expected_rate@1": ">= 0.85 (these are tokens the model already knows; high rate validates harness mechanics)",
        "n_heldout_docs": len(texts),
        "total_heldout_tokens": total_len,
    }
    write_emission_report(
        REPORTS / "05_emission_harness_validate.md",
        title="Phase 3 Emission Harness Validation — synthetic truth",
        tally=tally,
        n_sequences=len(sequences),
        extra=extra,
    )
    (REPORTS / "05_emission_harness_validate.json").write_text(
        json.dumps({"tally": tally.to_dict(), "extra": extra}, indent=2)
    )

    # --- Pass/fail criteria ---
    PASS_RATE = 0.85
    if tally.rate(1) >= PASS_RATE:
        print(f"\n[emission-validate] PASS: rate@1 = {tally.rate(1):.3f} >= {PASS_RATE}")
    else:
        print(f"\n[emission-validate] FAIL: rate@1 = {tally.rate(1):.3f} < {PASS_RATE}")
        print("  The model should emit these high-frequency tokens at high rate.")
        print("  Low rate indicates a bug in the harness, not the model.")


if __name__ == "__main__":
    main()
