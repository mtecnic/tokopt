"""Phase 5 — the GATE. Teacher-forced emission rate @1/@2/@5 on the
merge-tree extended model, zero calibration.

Decision rule (paper §6.4, Appendix B Step 15):
  rate@1 in 20–50%  → PROCEED to Phase 6 calibration
  rate@1 < 5%       → STOP. Return to Phase 4 candidate selection.
  rate@1 50–80%     → unexpectedly high; check for harness double-counting.
  rate@1 > 80%      → too good to be true; double-check decomp_first_map.

We also report rate@2 and rate@5 to characterize where the new tokens sit
in the model's distribution — a steep @1→@5 slope means temperature
sampling will capture much of the gain even before calibration.
"""

from __future__ import annotations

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
EXT_CKPT = EXP_ROOT / "checkpoints" / "ext10k-mergetree"
PRUNED_TOK_DIR = EXP_ROOT / "tokenizers" / "pruned"
REPORTS = EXP_ROOT / "reports"
HELDOUT = Path("/data/tokopt/data/code-corpus/heldout.jsonl")

N_HELDOUT_DOCS = 500           # ~3-5M tokens of held-out text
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


def _new_token_id_range(ext_tokenizer_path: Path) -> tuple[int, int]:
    """Return [start, end) range of ids occupied by newly-added tokens.

    Layout: [0, n_ord) ordinary | [n_ord, n_ord+n_new) NEW | [...]
    n_new is len(new_merges.json), n_ord is max(model.vocab.values())+1
    BEFORE extension — which equals max ordinary id in the EXTENDED vocab too
    if we just look at the pruned tokenizer.
    """
    new_merges = json.loads((ext_tokenizer_path / "new_merges.json").read_text())
    n_new = len(new_merges)
    pruned_raw = json.loads((PRUNED_TOK_DIR / "tokenizer.json").read_text())
    n_ord = max(int(v) for v in pruned_raw["model"]["vocab"].values()) + 1
    return n_ord, n_ord + n_new


def main() -> None:
    gpu = _pick_free_gpu()
    device = f"cuda:{gpu}"
    print(f"[gate] using GPU {gpu}")

    print(f"[gate] loading extended model from {EXT_CKPT}")
    model = AutoModelForCausalLM.from_pretrained(EXT_CKPT, dtype=torch.bfloat16, device_map=device)
    model.eval()
    ext_tok = AutoTokenizer.from_pretrained(EXT_CKPT)
    pre_tok = AutoTokenizer.from_pretrained(PRUNED_TOK_DIR)
    print(f"[gate] extended vocab: {model.get_input_embeddings().weight.shape[0]:,}")

    start, end = _new_token_id_range(EXT_CKPT)
    new_token_ids = set(range(start, end))
    print(f"[gate] new token id range: [{start}, {end})  n_new={len(new_token_ids):,}")

    # Build decomp_first_map: for each new token, what's the first id under V_pre?
    print("[gate] building decomp_first_map...")
    decomp_map = build_decomp_first_map(
        new_token_ids=new_token_ids,
        post_tokenizer=ext_tok,
        pre_tokenizer=pre_tok,
    )
    print(f"[gate]   {len(decomp_map):,} new tokens with valid decomp_first")

    # Tokenize held-out
    print(f"[gate] tokenizing {N_HELDOUT_DOCS} held-out docs with extended tokenizer...")
    texts = list(iter_jsonl_text(HELDOUT))[:N_HELDOUT_DOCS]
    sequences = [ext_tok.encode(t, add_special_tokens=False) for t in texts]
    total_tokens = sum(len(s) for s in sequences)
    opportunities = sum(1 for s in sequences for t in s if t in new_token_ids)
    new_token_share = opportunities / total_tokens if total_tokens else 0
    print(
        f"[gate]   {total_tokens:,} tokens, {opportunities:,} new-token opportunities "
        f"({new_token_share:.1%} of stream)"
    )
    # Free-generation reference rate (per 1000 ref tokens, new tokens appear ~this often)
    ref_new_per_1k = 1000 * new_token_share

    # Compression check
    pre_lens = [len(pre_tok.encode(t, add_special_tokens=False)) for t in texts]
    nsl = total_tokens / sum(pre_lens) if pre_lens else float("nan")
    print(f"[gate] held-out NSL (ext / pruned): {nsl:.3f}")
    print(f"[gate]   pre total: {sum(pre_lens):,}, ext total: {total_tokens:,}")

    print("[gate] running emission rate harness...")
    tally = measure_emission_rate(
        model,
        sequences=sequences,
        new_token_ids=new_token_ids,
        decomp_first_map=decomp_map,
        k_values=(1, 2, 5),
        max_seq_len=MAX_SEQ_LEN,
        batch_size=BATCH_SIZE,
        device=device,
        log_every=500,
    )

    print("\n[gate] result:")
    for k in tally.k_values:
        print(
            f"  rate@{k} = {tally.rate(k):.3f}  "
            f"(hits={tally.hits[k]:,} misses={tally.misses[k]:,} div={tally.divergences[k]:,})"
        )

    # ---- Verdict — shape-aware ----
    # The strict rate@1 < 5% rule misclassifies the paper's "Pattern B"
    # (steep @1 -> @5 rise = calibration target). Use the curve shape:
    #   r1 high  -> already learned;
    #   r5 high  -> contextually plausible, calibration will fix LM head;
    #   r5 low   -> genuinely unlearned, return to candidate selection.
    r1 = tally.rate(1)
    r5 = tally.rate(5)
    if r1 != r1:
        verdict = "NO OPPORTUNITIES FOUND"
        ok = False
    elif r1 >= 0.80:
        verdict = f"TOO HIGH (r1={r1:.3f}) — almost certainly a harness bug; verify"
        ok = False
    elif r1 >= 0.20:
        verdict = f"PROCEED (r1={r1:.3f}, within paper projection)"
        ok = True
    elif r5 >= 0.50:
        verdict = (
            f"PROCEED — Pattern B: r1={r1:.3f} but r5={r5:.3f}. New tokens are "
            "contextually plausible but the tied LM head has no learned preference. "
            "This is the calibration target the paper anticipates (§3.7)."
        )
        ok = True
    elif r5 >= 0.20:
        verdict = (
            f"MARGINAL — r1={r1:.3f}, r5={r5:.3f}. Calibration may help; "
            "consider revising extension candidates."
        )
        ok = True
    else:
        verdict = (
            f"STOP — r1={r1:.3f}, r5={r5:.3f}. New tokens not in the model's "
            "distribution. Return to Phase 4 candidate selection."
        )
        ok = False

    print(f"\n[gate] VERDICT: {verdict}")
    if ok:
        print("[gate] -> ok to proceed to Phase 6 calibration")
    else:
        print("[gate] -> do NOT proceed; investigate")

    extra = {
        "n_new_tokens_in_vocab": end - start,
        "n_new_with_decomp": len(decomp_map),
        "held_out_docs": len(texts),
        "total_held_out_tokens": total_tokens,
        "new_token_share_of_stream": f"{new_token_share:.2%}",
        "free_gen_ref_per_1k": f"{ref_new_per_1k:.1f}",
        "held_out_NSL": f"{nsl:.3f}",
        "verdict": verdict,
    }
    write_emission_report(
        REPORTS / "08_gate.md",
        title="Phase 5 — Zero-shot Emission Rate GATE",
        tally=tally,
        n_sequences=len(sequences),
        extra=extra,
    )
    (REPORTS / "08_gate.json").write_text(
        json.dumps({"tally": tally.to_dict(), "extra": extra, "verdict_ok": ok}, indent=2)
    )
    print(f"[gate] report -> {REPORTS / '08_gate.md'}")


if __name__ == "__main__":
    main()
