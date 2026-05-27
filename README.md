# tokopt

Post-hoc BPE tokenizer adaptation for deployed LLMs: script-aware pruning, leaf-aware structural pruning, continued BPE extension, and lightweight calibration on the embedding/LM-head.

End-to-end empirical validation on **Qwen3.5-4B** (multimodal, mixed linear+full attention, tied embeddings) for a **code + tool-call** deployment distribution. Reproducible in approximately **3 hours on a single RTX 3090**.

## Headline results

| metric | baseline | calibrated | result |
|---|---:|---:|---|
| BF16 bits/char on held-out code | 0.5199 | **0.4942** | **−4.9%** |
| Tokens to encode same text | 1.000× | **0.958×** | **−4.2%** |
| HumanEval pass@1 | 56.7% | 55.5% | within noise (−1σ) |
| INT4 model size | 4.4 GB | **3.6 GB** | **−18%** |
| Greedy generation vs baseline | — | byte-identical | preserved |
| Calibration cost | — | ~25 min on 1× RTX 3090 | one-time |

## Documents

- **[PAPER.md](PAPER.md)** — full research findings (~9,000 words). Method, all 8 phases of measurements, summary table, four method refinements including the negative result on hierarchical merge-tree initialization.
- **[REPRODUCE.md](REPRODUCE.md)** — step-by-step recipe for applying the pipeline to any HuggingFace byte-level BPE causal LM. 13 sections, prerequisites through minimal recipe.
- **[USAGE.md](USAGE.md)** — deployment docs for the calibrated model: BF16/INT4 loading, chat template, vLLM/llama.cpp serving, performance characteristics.
- **[docs/plan.md](docs/plan.md)** — the original 9-phase implementation plan.

## Quick start

```bash
# Install
uv venv .venv && source .venv/bin/activate && uv pip install -e .

# Smoke test
pytest tests/ -q                    # all 38 tests should pass

# Run the full pipeline on Qwen3.5-4B + code domain
python experiments/qwen3.5-4b-code/scripts/01_build_and_analyze.py
python experiments/qwen3.5-4b-code/scripts/02_prune.py
python experiments/qwen3.5-4b-code/scripts/03_surgery.py
python experiments/qwen3.5-4b-code/scripts/05_emission_harness_validate.py
python experiments/qwen3.5-4b-code/scripts/06_extend.py
python experiments/qwen3.5-4b-code/scripts/07_extend_surgery.py
python experiments/qwen3.5-4b-code/scripts/08_zero_shot_gate.py
python experiments/qwen3.5-4b-code/scripts/09_calibrate.py --max-steps 75 --out-tag cal75
```

Full reproduction (including ablations and benchmarks): see [REPRODUCE.md](REPRODUCE.md).

## Layout

```
src/tokopt/             # the toolkit
  corpus.py             # corpus assembly + deterministic partitioning
  analyze.py            # Zipf + script classification
  prune.py              # script-aware + leaf-aware iterative pruning
  surgery.py            # embedding slicing + merge-tree / flat-FVT init
  emission.py           # teacher-forced emission rate @k harness
  extend.py             # incremental continued BPE
  calibrate.py          # (placeholder; logic lives in experiment scripts)
  validate.py           # round-trip and behavioral validation primitives

experiments/qwen3.5-4b-code/
  scripts/              # 14 sequential experiment scripts
  reports/              # all measurement reports (markdown + JSON)
  tokenizers/           # pruned + extended tokenizer artifacts (small)
  # checkpoints/        # gitignored (62 GB)

tests/                  # 38 unit + integration tests
```

## What's included in this repo

- The full `tokopt` toolkit (Python package)
- All 14 experiment scripts (numbered 01–14)
- Every measurement report from the Qwen3.5-4B + code-domain run (markdown summaries + JSON data + plots)
- 38 unit tests covering the pruning cascade, emission rate semantics, embedding init, and tokenizer surgery
- The three papers (`PAPER.md`, `REPRODUCE.md`, `USAGE.md`)

## What's NOT included

- Model checkpoints (~62 GB across all pipeline variants — too large; reproduce locally or contact for HF release)
- Corpus data (~330 MB — download instructions in `REPRODUCE.md`)
- Python venv (`.venv/`, `.venv-quant/`)

## Status

Production-ready toolkit, with the caveats from `PAPER.md` §6:
- Tested on one model (Qwen3.5-4B), one domain (code + tool-calls), one tokenizer family (byte-level BPE)
- Hierarchical merge-tree init is equivalent to flat-FVT for shallow extensions; flat-FVT is the recommended default
- Calibration produces a small but real AWQ INT4 interaction (+0.0057 bpc); does not erode the BF16 gain

## License

Apache-2.0

## Citation

```bibtex
@misc{wienandt2026reshaping,
  author = {Nic Wienandt},
  title  = {Reshaping the Zipf Curve: Script-Aware Pruning and Continued BPE
            Extension for Domain-Optimized LLM Tokenizers},
  year   = {2026},
}

@misc{wienandt2026empirical,
  author = {Nic Wienandt},
  title  = {Empirical Validation of Post-Hoc BPE Tokenizer Adaptation:
            A Full Pipeline Study on Qwen3.5-4B},
  year   = {2026},
}
```

## Contact

Nic Wienandt — nic@foxvalleyai.org
Fox Valley AI Foundation — github.com/mtecnic
