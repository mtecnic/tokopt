# tokopt implementation plan

Companion to *Reshaping the Zipf Curve* (Wienandt 2026). Maps the paper's
20-step protocol (Appendix B) to a 9-phase implementation. Each phase ends
with a clear deliverable; Phase 5 is the decisive go/no-go gate before any
serious compute is committed.

## Target

Reference model: **Qwen3-8B**, code domain. Fits on a single RTX 3090.
Generalizes to Qwen3-Coder-Next 80B and Llama-3.1-70B once the harness
is validated.

## Hardware

4× RTX 3090 (96GB total).
- Phases 1–5: 1 GPU
- Phase 6: 1 GPU × ~8h (Qwen3-8B + LoRA fits in 24GB)
- Phase 8: parallelize quant configs across GPUs
- Phase 9: 1 GPU llama.cpp, optionally 1 GPU vLLM

Data lives on `/data` (458GB NVMe, 227GB free). Project root is
`/data/tokopt`, symlinked to `~/development/tokopt`.

## Phases

| # | Steps | What | Risk | Compute |
|---|-------|------|------|---------|
| 0 | — | Scaffold project, venv, deps | low | CPU |
| 1 | 1–5 | Corpus assembly + Zipf + script analysis | **premise-kill** | CPU |
| 2 | 6–9 | Pruning + embedding surgery + sanity | merge graph integrity | 1 GPU |
| 3 | 10 | Emission-rate harness (the instrument) | wrong harness → all numbers wrong | 1 GPU |
| 4 | 11–13 | Continued BPE + merge-tree init (+FVT) | tree topology bugs | CPU |
| 5 | 14–15 | **Zero-shot validation + GATE** | go/no-go | 1 GPU |
| 6 | 16 | LoRA calibration | silent unfreezing | 1 GPU × 8h |
| 7 | 17 | Post-cal measurement + init ablation | matched-budget fairness | 1 GPU × 8h |
| 8 | 18–19 | Benchmarks + AWQ/GPTQ interaction | calib-corpus tokenization | 2–4 GPUs |
| 9 | 20 | Throughput + GGUF export | adapter merge timing | 1–2 GPUs |

## Engineering risk callouts (per phase)

1. **Tied embeddings.** Qwen3 likely uses `tie_word_embeddings=True`.
   Surgery must handle this — independent slicing silently doubles params
   and breaks the LM head. Audit config in Phase 0.
2. **Merge graph integrity.** A merge `(a,b)→c` is invalid if a or b were
   pruned. Iterative leaf-prune handles cascades but needs a unit test.
3. **Emission harness perf.** KV-cache the prefix, advance one token per
   opportunity. Naive O(opportunities × prefix_length) is unaffordable.
4. **Special tokens.** `<|im_start|>`, `<|endoftext|>`, chat-template
   tokens — unconditional allowlist before any pruning.
5. **AWQ calibration tokenization.** Re-tokenize per model (correct) or
   use a tokenization-agnostic byte-level set. Document the choice.

## The gate (Phase 5)

Emission rate @1 on held-out, zero-shot, with merge-tree init:
- **20–50%** → proceed to Phase 6 calibration.
- **<5%**    → stop. Return to Phase 4 candidate selection. The new tokens
              are not contextually predictable; calibration won't fix this.
- **50–80%** → unexpectedly high. Verify the harness is not double-counting
              hits; this would indicate either a bug or an exceptionally
              well-aligned corpus.

## File layout (final, on completion)

```
src/tokopt/
  corpus.py        analyze.py       prune.py         surgery.py
  extend.py        emission.py      calibrate.py     validate.py
  quant_check.py   bench.py         gguf_export.py   cli.py
experiments/qwen3-8b-code/
  configs/         tokenizers/      checkpoints/     logs/    reports/
data/code-corpus/  (raw + partitioned, on /data drive)
tests/
docs/plan.md       (this file)
```
