"""Phase 4a — candidate mining + continued BPE on the pruned vocab.

Outputs:
    experiments/qwen3.5-4b-code/tokenizers/ext10k/tokenizer.json
    experiments/qwen3.5-4b-code/tokenizers/ext10k/tokenizer_config.json
    experiments/qwen3.5-4b-code/tokenizers/ext10k/id_map.json   (copied)
    experiments/qwen3.5-4b-code/tokenizers/ext10k/new_merges.json
    experiments/qwen3.5-4b-code/reports/06_candidates_top.tsv
    experiments/qwen3.5-4b-code/reports/06_extend.md

Strategy: tokenize a SAMPLE of the analysis split with the pruned tokenizer,
mine top-K adjacent pair candidates (for human inspection), then run continued
BPE to add N new merges. Use a corpus sample to keep this CPU-only step
manageable; the most frequent pairs dominate regardless of total size.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from transformers import AutoTokenizer

from tokopt.corpus import iter_jsonl_text
from tokopt.extend import (
    ExtendConfig,
    continued_bpe,
    mine_adjacent_pairs,
    shift_added_tokens_in_config,
    write_extended_tokenizer,
)

EXP_ROOT = Path("/data/tokopt/experiments/qwen3.5-4b-code")
PRUNED_TOK = EXP_ROOT / "tokenizers" / "pruned"
OUT_TOK = EXP_ROOT / "tokenizers" / "ext10k"
REPORTS = EXP_ROOT / "reports"
ANALYSIS_JSONL = Path("/data/tokopt/data/code-corpus/analysis.jsonl")

CORPUS_TOKEN_BUDGET = 4_000_000   # sample cap for BPE pass
N_NEW_MERGES = 10_000
MIN_PAIR_COUNT = 50


def main() -> None:
    OUT_TOK.mkdir(parents=True, exist_ok=True)

    print(f"[ext] loading pruned tokenizer from {PRUNED_TOK}")
    tok = AutoTokenizer.from_pretrained(PRUNED_TOK)
    backend = tok.backend_tokenizer
    base_vocab = backend.get_vocab()
    print(f"[ext] base vocab: {len(base_vocab):,}")

    inv = {v: k for k, v in base_vocab.items()}

    # ---- 1. Tokenize a sampled portion of the analysis split ----
    print(f"[ext] tokenizing analysis split (cap={CORPUS_TOKEN_BUDGET:,} tokens)...")
    t0 = time.time()
    sequences_ids: list[list[int]] = []
    n_tokens = 0
    for text in iter_jsonl_text(ANALYSIS_JSONL):
        ids = tok.encode(text, add_special_tokens=False)
        sequences_ids.append(ids)
        n_tokens += len(ids)
        if n_tokens >= CORPUS_TOKEN_BUDGET:
            break
    print(f"[ext]   {len(sequences_ids):,} sequences, {n_tokens:,} tokens in {time.time()-t0:.1f}s")

    # Convert id sequences to vocab-string sequences (BPE operates on strings)
    sequences: list[list[str]] = [[inv[i] for i in s] for s in sequences_ids]

    # ---- 2. Mine top-K candidates (informational) ----
    print("[ext] mining top adjacent pairs (top 20,000)...")
    t0 = time.time()
    top_candidates = mine_adjacent_pairs(sequences, top_k=20_000)
    print(f"[ext]   done in {time.time()-t0:.1f}s")
    tsv_path = REPORTS / "06_candidates_top.tsv"
    with tsv_path.open("w") as f:
        f.write("rank\tcount\tleft\tright\tmerged\n")
        for rank, ((a, b), count) in enumerate(top_candidates, start=1):
            # Decode to readable form for inspection
            from tokopt.prune import make_decoder, load_tokenizer_data
            # (do decoder construction once outside loop in real prod; here it's cheap)
            break
    # Re-do with decoder constructed once
    from tokopt.prune import load_tokenizer_data, make_decoder
    td = load_tokenizer_data(PRUNED_TOK / "tokenizer.json")
    decode = make_decoder(td)
    with tsv_path.open("w") as f:
        f.write("rank\tcount\tleft\tright\tmerged_decoded\n")
        for rank, ((a, b), count) in enumerate(top_candidates, start=1):
            merged_text = decode(a + b)
            # Escape tabs/newlines for TSV
            mt = merged_text.replace("\t", "\\t").replace("\n", "\\n")
            f.write(f"{rank}\t{count}\t{a}\t{b}\t{mt}\n")
    print(f"[ext]   wrote {tsv_path}")

    # ---- 3. Continued BPE ----
    print(f"[ext] running continued BPE: target {N_NEW_MERGES} new merges, min count {MIN_PAIR_COUNT}")
    # Pull existing merges from the pruned tokenizer
    pruned_raw = json.loads((PRUNED_TOK / "tokenizer.json").read_text())
    existing_merges_raw = pruned_raw["model"]["merges"]
    existing_merges: list[tuple[str, str]] = []
    for m in existing_merges_raw:
        if isinstance(m, list):
            existing_merges.append((m[0], m[1]))
        else:
            l, r = m.split(" ", 1)
            existing_merges.append((l, r))

    t0 = time.time()
    cfg = ExtendConfig(
        n_new_merges=N_NEW_MERGES, min_pair_count=MIN_PAIR_COUNT,
        corpus_token_budget=CORPUS_TOKEN_BUDGET,
    )
    result = continued_bpe(sequences, base_vocab, existing_merges, cfg)
    elapsed = time.time() - t0
    print(
        f"[ext] done in {elapsed:.1f}s: {result.iterations:,} merges added, "
        f"last_count={result.last_count}, final_vocab={result.final_vocab_size:,}"
    )
    print(f"[ext] diagnostics: {result.diagnostics}")

    # ---- 4. Write extended tokenizer ----
    inserted = write_extended_tokenizer(
        base_tokenizer_path=PRUNED_TOK / "tokenizer.json",
        new_merges=result.new_merges,
        new_token_strs=result.new_token_strs,
        out_path=OUT_TOK / "tokenizer.json",
    )
    shift_added_tokens_in_config(
        src_config_path=PRUNED_TOK / "tokenizer_config.json",
        dst_config_path=OUT_TOK / "tokenizer_config.json",
        n_new=len(result.new_merges),
    )
    for f in ("chat_template.jinja", "id_map.json"):
        if (PRUNED_TOK / f).exists():
            shutil.copy(PRUNED_TOK / f, OUT_TOK / f)
    (OUT_TOK / "new_merges.json").write_text(
        json.dumps([list(m) for m in result.new_merges])
    )
    print(f"[ext] wrote {OUT_TOK}")

    # ---- 5. Round-trip + compression spot-check ----
    print("[ext] loading extended tokenizer for verification...")
    ext_tok = AutoTokenizer.from_pretrained(OUT_TOK)
    base_tok = AutoTokenizer.from_pretrained(PRUNED_TOK)

    in_domain = [
        "def fibonacci(n):\n    if n == 0:\n        return 0\n    elif n == 1:\n        return 1\n    return fibonacci(n-1) + fibonacci(n-2)",
        '{"tool_call": {"name": "search", "arguments": {"query": "python"}}}',
        "for i in range(100):\n    print(i)\n",
        "ls -la | grep '\\.py$' | head -20",
    ]
    base_lens = [len(base_tok.encode(s, add_special_tokens=False)) for s in in_domain]
    ext_lens = [len(ext_tok.encode(s, add_special_tokens=False)) for s in in_domain]
    nsl = sum(ext_lens) / sum(base_lens)
    rt_ok = all(ext_tok.decode(ext_tok.encode(s, add_special_tokens=False)) == s for s in in_domain)
    print(f"[ext] in-domain NSL (ext/pruned): {nsl:.3f}  base={base_lens} ext={ext_lens}")
    print(f"[ext] round-trip OK: {rt_ok}")

    # ---- 6. Report ----
    n_new = len(result.new_merges)
    sample_merges = list(zip(
        [decode(s) for s in result.new_token_strs[:30]],
        [result.last_count] * 30,  # we don't track per-merge counts in the result; use last
        strict=False,
    ))
    lines = [
        "# Phase 4a Extension Report — Qwen3.5-4B code\n",
        "## Setup\n",
        f"- corpus token budget for BPE: {CORPUS_TOKEN_BUDGET:,}",
        f"- target new merges: {N_NEW_MERGES:,}",
        f"- min pair count: {MIN_PAIR_COUNT}",
        f"- base (pruned) vocab: {len(base_vocab):,}",
        "",
        "## Results\n",
        f"- new merges added: **{n_new:,}**",
        f"- final vocab (BPE only): **{result.final_vocab_size:,}** ({result.final_vocab_size - len(base_vocab):,} added)",
        f"- last merge count (freq): {result.last_count}",
        f"- BPE wall time: {elapsed:.1f}s",
        f"- diagnostics: {result.diagnostics}",
        "",
        "## Compression spot-check (in-domain text)\n",
        f"- NSL (ext / pruned): **{nsl:.3f}** (closer to 0 = more compression)",
        f"- per-sample base lens: {base_lens}",
        f"- per-sample ext lens: {ext_lens}",
        f"- round-trip OK: {rt_ok}",
        "",
        "## First 30 new tokens (decoded)\n",
    ]
    for i, tok_str in enumerate(result.new_token_strs[:30], 1):
        decoded = decode(tok_str)
        # Escape backticks for safety in code spans
        disp = repr(decoded)
        lines.append(f"{i}. `{disp}`")
    lines += [
        "",
        f"## Next\n",
        "- 07_extend_surgery.py: apply merge-tree init (and flat-FVT baseline)",
        "  to produce two extended model checkpoints.",
        "- Then 08_zero_shot_gate.py runs the harness on the merge-tree variant",
        "  for the Phase 5 GO/NO-GO gate.",
        "",
    ]
    (REPORTS / "06_extend.md").write_text("\n".join(lines))
    print(f"[ext] report -> {REPORTS / '06_extend.md'}")


if __name__ == "__main__":
    main()
