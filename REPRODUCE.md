# Reproducing tokopt on any HuggingFace BPE-tokenized causal LM

This guide is a step-by-step recipe for applying the tokopt pipeline to any HF causal LM that uses a byte-level BPE tokenizer (Qwen3.5, Qwen3, Llama-3.x, Mistral, etc.). The reference pipeline targets Qwen3.5-4B on a code-and-toolcall domain; substituting another model + domain is a matter of three configuration changes.

Total wall time on a single RTX 3090: **~3 hours** for the full pipeline.

---

## 0. Prerequisites

**Hardware:** one CUDA GPU with ≥20 GB VRAM. CPU-only stages additionally need ~16 GB RAM. ~30 GB disk for the project + corpus + checkpoints (more if comparing multiple variants).

**Software:** Python 3.12, [`uv`](https://github.com/astral-sh/uv) (or pip), git. CUDA toolchain matching the torch wheel you install.

**HuggingFace:** an account if your target model is gated. `huggingface-cli login` if needed.

**Data drive note:** put the project on a drive with at least 30 GB free. The reference project lives at `/data/tokopt` (NVMe, 222 GB free) with a symlink to `~/development/tokopt` for convenience. Avoid the system root partition — checkpoints accumulate.

### 0.1 Clone and install

```bash
cd /data
git clone <repo-url> tokopt
cd tokopt
ln -s /data/tokopt /home/$USER/development/tokopt   # optional convenience

uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e .
uv pip install pytest pytest-xdist ruff      # dev extras
```

For calibration on architectures with non-standard attention (Qwen3, Qwen3.5, Mamba-flavored), also install:

```bash
uv pip install flash-linear-attention      # only if your model uses linear/delta-rule attention
```

For Phase 8c (quantization interaction check) you'll create a *separate* venv (see §8c).

### 0.2 Smoke test

```bash
pytest tests/ -q
```

All tests (currently 38) should pass. If they don't, fix before proceeding — the pruning/extension code has subtle correctness bugs that the test suite catches (merge filter, byte decoder, label shift, tied-embedding surgery, tie-breaking).

### 0.3 Configure your target

Pick a model. Verify:

```bash
python -c "
from transformers import AutoConfig, AutoTokenizer
m = 'YOUR_MODEL_HERE'                   # e.g. 'Qwen/Qwen3.5-4B'
c = AutoConfig.from_pretrained(m)
t = AutoTokenizer.from_pretrained(m)
print('arch:', c.architectures)
print('tied:', getattr(c, 'tie_word_embeddings', None) or getattr(getattr(c, 'text_config', None), 'tie_word_embeddings', None))
print('vocab:', t.vocab_size, 'special:', len(t.added_tokens_decoder))
print('class:', type(t).__name__)
print('decoder:', t.backend_tokenizer.decoder)
"
```

Make sure: (a) the tokenizer reports as byte-level BPE, (b) you know whether embeddings are tied, (c) the special-token count makes sense. If the model is **multimodal**, audit which special tokens are structural (vision/audio/image/video sentinels) — they all need to be allowlisted unconditionally.

Download the weights (or let the first model load do it):

```bash
huggingface-cli download YOUR_MODEL_HERE --include "*.safetensors" "*.json" "tokenizer*" "chat_template*"
```

---

## 1. Set up the experiment directory

The reference project organizes everything under `experiments/<MODEL>-<DOMAIN>/`:

```bash
mkdir -p experiments/qwen3.5-4b-code/{scripts,tokenizers,checkpoints,logs,reports}
mkdir -p data/code-corpus
```

For a new target, copy the reference scripts and edit the constants at the top of each file:

```bash
cp -r experiments/qwen3.5-4b-code experiments/yourmodel-yourdomain
# Edit MODEL = "..." and EXP_ROOT = "..." in every script under scripts/
```

Constants to update in each script:
- `MODEL` (HF model id)
- `EXP_ROOT` (experiment directory)
- corpus paths in `01_build_and_analyze.py`
- `LATIN_CODE_SCRIPTS` / `keep_scripts` in `02_prune.py` if your domain needs different writing systems

---

## 2. Phase 1 — Corpus + Zipf + script analysis (CPU only, ~7 min)

**Goal:** characterize the deployment distribution, identify the Zipf elbow, build the pruning budget proposal. This is the kill-the-premise gate — if the framework can't help on your distribution, you find out before spending any GPU time.

### 2.1 Assemble the corpus

Define one loader function per data source in `src/tokopt/corpus.py`. The reference loaders:

```python
def load_evol_codealpaca() -> Iterator[tuple[str, str]]:
    from datasets import load_dataset
    ds = load_dataset("theblackcat102/evol-codealpaca-v1", split="train")
    for row in ds:
        text = (row["instruction"] or "") + "\n\n" + (row["output"] or "")
        if text.strip():
            yield ("evol-codealpaca", text)
```

Register your loaders in the `SOURCES` dict at the bottom of `corpus.py`. Aim for **100–500M characters total**, drawn from sources representative of your deployment distribution.

### 2.2 Run the analysis

```bash
python experiments/yourmodel-yourdomain/scripts/01_build_and_analyze.py
```

This will:
1. Stream all sources, deduplicate by content hash, partition deterministically into analysis/calibration/heldout (70/15/15) → `data/<domain>/{analysis,calibration,heldout}.jsonl`
2. Tokenize the analysis split → `reports/zipf.png`, `reports/zipf.json`, `reports/freq.json`
3. Classify every vocabulary token by Unicode script → full breakdown in `reports/01_analysis.md`

### 2.3 Decision: proceed or stop?

Read `reports/01_analysis.md`. The framework's premise holds for your deployment if:

- **Active vocabulary coverage < 50%** of total vocab on a corpus of 50M+ tokens. (Reference: 33.2%.)
- **Script-pruning budget > 30%** of vocab (non-keep scripts have minimal occurrence rate).
- **Zipf elbow** is well-defined (not near the tail of the active vocabulary).

If your distribution is general-purpose multilingual / multimodal in actual deployment usage, the framework's premise is weaker. Stop here.

If at least two of the three criteria hold strongly, proceed.

---

## 3. Phase 2 — Pruning, embedding surgery, sanity (~5 min)

### 3.1 Configure pruning targets

In `02_prune.py`:

```python
LATIN_CODE_SCRIPTS = {"latin", "ascii"}   # adjust for your domain
FREQ_THRESHOLD = 0                        # drop tokens with corpus freq <= this
```

For non-Latin domains, swap in the appropriate script set: `{"cjk"}` for Chinese, `{"arabic"}` for Arabic, etc. The byte-fallback (256 single-byte tokens) and ALL special/added tokens are unconditionally retained regardless of script.

### 3.2 Run pruning + surgery

```bash
python experiments/yourmodel-yourdomain/scripts/02_prune.py
python experiments/yourmodel-yourdomain/scripts/03_surgery.py        # CPU, ~5 min
```

`02_prune.py` produces:
- `tokenizers/pruned/tokenizer.json` (pruned vocab + merges, IDs compacted)
- `tokenizers/pruned/tokenizer_config.json` (with remapped added_tokens_decoder IDs — critical for AutoTokenizer)
- `tokenizers/pruned/id_map.json` (old_id → new_id, consumed by surgery)
- `reports/02_prune.md` (stats + round-trip pass/fail)

`03_surgery.py` produces:
- `checkpoints/pruned/` (sliced model with shrunken embedding + LM head)

### 3.3 Validate

**Round-trip:** `02_prune.py` runs Stage 1 of the validation pipeline automatically. Both in-domain and out-of-domain (pruned-script) samples must round-trip correctly. If they don't, investigate before proceeding.

**Tied embeddings:** `03_surgery.py` asserts `in_emb.weight.data_ptr() == out_emb.weight.data_ptr()` after slicing. If tied was True before surgery and becomes False after, slicing has silently desynchronized the input and output — fix `surgery.py` before proceeding.

**Sanity inference:** run `04_sanity.py` once a GPU is free:

```bash
python experiments/yourmodel-yourdomain/scripts/04_sanity.py
```

This greedy-decodes the same 5 prompts on baseline and pruned, side by side. Reference result on Qwen3.5-4B: byte-identical generations. On your model: results should be at least *plausibly equivalent* (small token-level variation acceptable; complete divergence or repetitive loops indicate a problem with pruning).

---

## 4. Phase 3 — Emission rate harness validation (~3 min)

The teacher-forced emission rate@k harness is the most important measurement instrument in the pipeline. Validate it before depending on it.

```bash
python experiments/yourmodel-yourdomain/scripts/05_emission_harness_validate.py
```

This runs the harness on the **pruned** model (no extensions exist yet) using **synthetic new tokens** — a handful of high-frequency existing tokens (`Ġreturn`, `Ġprint`, `ĠĠĠĠ`, etc.) artificially marked as "new". Because the model already emits these tokens, the harness should report a very high emission rate. Reference: **rate@1 = 0.985** on 601 opportunities.

If the harness reports a much lower rate (< 0.7), there is a bug — usually in opportunity-finding or in argmax extraction. **Do not proceed past this gate.** The Phase 5 result will be uninterpretable if the harness is wrong.

---

## 5. Phase 4 — Continued BPE extension (~15 min)

### 5.1 Run extension and merge-tree / flat-FVT init

```bash
python experiments/yourmodel-yourdomain/scripts/06_extend.py
python experiments/yourmodel-yourdomain/scripts/07_extend_surgery.py
```

`06_extend.py` does:
1. Tokenize a 4M-token sample of the analysis split with the pruned tokenizer (fast, ~30s)
2. Mine top-20K adjacent-pair candidates → `reports/06_candidates_top.tsv` (human-readable; review for sanity)
3. Run incremental continued BPE with position-indexed updates → up to `N_NEW_MERGES` new merges (default 10,000; stops early on `MIN_PAIR_COUNT` floor)
4. Write extended tokenizer at `tokenizers/ext10k/`

`07_extend_surgery.py` produces **two** model checkpoints, both with the extended tokenizer:
- `checkpoints/ext10k-mergetree/` (hierarchical merge-tree init)
- `checkpoints/ext10k-flatfvt/` (flat-FVT baseline for Phase 7 ablation)

### 5.2 Configuration knobs

In `06_extend.py`:
- `CORPUS_TOKEN_BUDGET`: sample size for BPE (default 4M). Most-frequent patterns dominate; sampling under-counts the very low-frequency merges but doesn't affect the top ranks. Increase if you want deeper extensions.
- `N_NEW_MERGES`: target merge count. Reference 10K. Larger extensions add diminishing-return tokens; smaller extensions miss compression opportunities.
- `MIN_PAIR_COUNT`: termination threshold. Set to roughly `CORPUS_TOKEN_BUDGET / 100,000` to capture patterns that fire at least once per ~100K tokens.

### 5.3 Sanity check on candidates

Open `reports/06_candidates_top.tsv` and look at the top 50–100 entries. They should be obvious deployment-specific patterns. Reference (code+toolcalls): indent depths (`\n   `, `\n       `), code-block fences (`\n```), statement endings (`):\n`, `;\n`, ` {\n`), common bigrams (` of the`, ` in the`). If your top candidates look random or dominated by non-meaningful byte sequences, your corpus assembly is broken.

---

## 6. Phase 5 — The Gate (Step 15)

This is the decisive go/no-go.

```bash
python experiments/yourmodel-yourdomain/scripts/08_zero_shot_gate.py
```

Runs the validated harness on the merge-tree-initialized extended model **with no calibration**, over 500 held-out documents.

### 6.1 Verdict logic (shape-aware)

Read `reports/08_gate.md`. Reference numbers (Qwen3.5-4B code): rate@1 = 0.000, rate@2 = 0.496, rate@5 = 0.864.

| pattern | rate@1 | rate@5 | verdict |
|---|---|---|---|
| A (broken extension) | < 5% | < 20% | **STOP** — return to Phase 4 candidate selection |
| B (calibration target) | < 5% | ≥ 50% | **PROCEED** — Pattern B, calibration will close the gap |
| C (paper projection) | 5–50% | ≥ 50% | **PROCEED** — standard calibration justified |
| D (already learned) | 50–80% | ≥ 80% | **PROCEED** — minimal calibration needed |
| E (suspicious) | ≥ 80% | ≥ 95% | **INVESTIGATE** — likely a harness or decomp_first_map bug |

For Patterns A and E, do not proceed to calibration without first investigating. Pattern A means your extension candidates are not in the model's distribution at all (revise candidate selection in Phase 4). Pattern E means your harness is double-counting or your decomp_first_map is wrong (see §6.2).

### 6.2 Bfloat16 tie-breaking caution

Before reporting a `rate@1` < 5% as a real result, verify that the harness uses `pred.argmax()` (not `pred.topk(k).indices[0]`) for the hit@1 check. Under bfloat16 with large vocabularies, ties at the maximum logit value are common, and the two functions resolve them differently. If you see hit counts in the single digits, the diagnostic in `scripts/08c_compare_paths.py` will reveal whether they are real or tie-breaking artifacts.

---

## 7. Phase 6 — Calibration

### 7.1 Smoke test first (~5 min)

Before committing to a full calibration run, confirm the script works end-to-end:

```bash
python experiments/yourmodel-yourdomain/scripts/09_calibrate.py \
    --max-docs 200 --epochs 1 --out-tag smoketest
```

Check that:
- Baseline PPL is reasonable for your domain (single-digit for code; double-digit for natural text).
- Loss decreases between log entries.
- Final embedding checkpoint is saved.

If baseline PPL is in the thousands, you have the label-shift bug — make sure `_collate` passes the same tensor as both `input_ids` and `labels`; HuggingFace's loss function shifts internally.

### 7.2 Full calibration with checkpoint-every-N

```bash
python experiments/yourmodel-yourdomain/scripts/09_calibrate.py \
    --max-steps 100 --ckpt-every 25 --out-tag cal100
```

Reference settings: batch size 1, gradient accumulation 16, sequence length 2048, learning rate 2e-4, AdamW (β = 0.9/0.95, wd = 0.01), gradient norm clip 1.0, bfloat16 forward, fp32 optimizer state. Gradient checkpointing **must** be enabled — without it the activation memory exceeds 24 GB for a 4B model. `enable_input_require_grads()` must be called so that gradients reach the embedding through the frozen body.

Reference wall time on RTX 3090: ~20 sec per optimizer step. 100 steps ≈ 35 min.

### 7.3 Measure the saturation curve

```bash
python experiments/yourmodel-yourdomain/scripts/11_saturation_curve.py \
    --include-baseline \
    --snaps checkpoints/ext10k-mergetree-cal100/step000{25,50,75,100}/embed.pt \
    --snap-labels step25 step50 step75 step100 \
    --out-tag cal100_curve
```

Produces `reports/11_cal100_curve.md` with rate@1/@2/@5 for the zero-shot baseline plus each checkpoint, sharing one model load (much faster than evaluating each separately).

### 7.4 Identifying the right stopping point

Reference saturation: rate@1 climbs 0 → 74% (step 25) → 82% (step 50) → 85% (step 75), then drifts slightly (84% at step 100). For your model:
- If you see monotonic improvement through step 100, your model is still learning — extend to step 200/300.
- If you see saturation (Δ < 1pp between consecutive 25-step checkpoints), stop there.
- If you see regression past saturation (a step's rate@1 drops > 2pp from peak), you're past optimal — use the peak checkpoint.

---

## 8. Phase 7 — Initialization ablation (optional but recommended)

To check whether your extension is shallow (depth-1 dominated, where merge-tree and flat-FVT are equivalent) or deep (where they may diverge):

```bash
python experiments/yourmodel-yourdomain/scripts/09_calibrate.py \
    --src checkpoints/ext10k-flatfvt \
    --max-steps 100 --ckpt-every 25 --out-tag cal100

python experiments/yourmodel-yourdomain/scripts/11_saturation_curve.py \
    --base checkpoints/ext10k-flatfvt \
    --include-baseline \
    --snaps checkpoints/ext10k-flatfvt-cal100/step000{25,50,75,100}/embed.pt \
    --snap-labels step25 step50 step75 step100 \
    --out-tag flatfvt_cal100_curve
```

Compare the two saturation curves. If at every step the rate@1 values are within ~1pp (~1σ for n = 10K opportunities), your extension is shallow-dominated and flat-FVT is the right default for your use case. If the merge-tree variant consistently leads by ≥ 5pp at early steps, the hierarchical init is paying off — keep it.

Reference Qwen3.5-4B code result: differences within 1σ at every step → flat-FVT is equivalent and simpler.

---

## 9. Phase 8 — Benchmarks

### 9.1 Perplexity head-to-head

```bash
python experiments/yourmodel-yourdomain/scripts/12_perplexity_compare.py --batch-size 2
```

Compares baseline / pruned / extension-zero-shot / calibrated on the same held-out text using **bits-per-character** (tokenization-invariant) plus PPL_self (informative within each tokenizer).

Reference: pruned ≈ baseline (within 1%), extension-zero-shot blows up (+52% bpc), calibrated beats baseline (−4.9% bpc).

### 9.2 HumanEval

```bash
python experiments/yourmodel-yourdomain/scripts/13_humaneval.py --targets baseline ext_cal75
```

Uses `lm-eval` `humaneval` task. `HF_ALLOW_CODE_EVAL=1` is set automatically; the runner sandboxes Python execution. Requires the `--confirm_run_unsafe_code` flag, also set automatically.

Reference: baseline 56.7%, ext_cal75 55.5%. Δ = −1.2pp, well within 1σ on n=164.

### 9.3 AWQ INT4 quantization interaction (separate venv)

llm-compressor has dependency conflicts with the main pipeline. Use a separate venv:

```bash
cd /data/tokopt
uv venv --python 3.12 .venv-quant
source .venv-quant/bin/activate
uv pip install --prerelease=allow "llmcompressor>0.10.0.2"
uv pip install --upgrade "transformers>=5.8"
```

Quantize from this venv:

```bash
source .venv-quant/bin/activate
python experiments/yourmodel-yourdomain/scripts/14a_quantize.py
```

Then eval from main venv:

```bash
source .venv/bin/activate
python experiments/yourmodel-yourdomain/scripts/14b_eval_quant.py --batch-size 1
```

Reference: baseline INT4 takes essentially zero quant cost (+0.0001 bpc), calibrated takes a small but real cost (+0.0057 bpc), and the calibrated INT4 model is still 3.6% more compressive than the baseline INT4 model on target text.

### 9.4 Architecture-specific quantization caveats

If your target uses non-standard attention (linear, gated delta-rule, Mamba), the `ignore` list in `14a_quantize.py` must skip those layers:

```python
recipe = GPTQModifier(
    targets="Linear",
    scheme="W4A16",
    ignore=["lm_head", "re:.*linear_attn.*"],  # add patterns for your arch
)
```

For mainstream-attention models (Llama, Mistral, Qwen3 non-coder), `autoawq` itself works and `llm-compressor` is optional.

---

## 10. Common pitfalls and how to detect them

A non-exhaustive list of bugs we hit and how the test suite / validation steps catch each:

| pitfall | symptom | caught by |
|---|---|---|
| Wrong byte-level decoder (using `ByteLevel.alphabet()` indexed) | Mass "mixed" classification of common ASCII tokens; only ~5K vocab survives pruning | `make_decoder` matches HF `tokenizer.decode` on sample tokens |
| Merge filter ignores dropped output token | Cascade pruning doesn't propagate; intermediate tokens never become leaves | `test_cascade_through_chain`, `test_iterative_drops_unused_leaves_only` |
| Special tokens not in `id_map` after pruning | Encoded IDs exceed model embedding range → out-of-bounds on forward pass | `test_id_compaction_via_apply`; integration: AutoTokenizer + AutoModel encode/forward sanity |
| `tokenizer_config.json` not rewritten with new IDs | `<|im_end|>` etc. resolve to old IDs (~248K) that no longer exist | `test_rewrite_tokenizer_config_remaps_ids`; integration: `tok.eos_token_id` matches `id_map`'s remapped value |
| Independent slicing of tied embeddings | Silent doubling of vocab embedding params; LM head desynchronizes from input embed | `test_extend_model_embeddings`; runtime: assert `in_emb.weight.data_ptr() == out_emb.weight.data_ptr()` post-slice |
| Label double-shift in calibration | Baseline PPL in thousands instead of single digits | smoke test (`--max-docs 200`) shows baseline PPL ≈ 8 on first try |
| `topk[0]` vs `argmax()` tie-breaking | Apparent rate@1 inflated by 1–5% from spurious ties | `test_emission_tally_argmax_overrides_topk0_on_ties`; diagnostic script `08c_compare_paths.py` |
| Gradient checkpointing without `enable_input_require_grads()` | Embedding gradient never propagated; loss decreases negligibly | smoke test loss curve shows no decrease |
| llm-compressor + transformers 5.x in same venv | `TORCH_INIT_FUNCTIONS` import error | use separate `.venv-quant`; document in README |
| OOM at CE loss with large vocab | Baseline-PPL eval crashes on 248K-vocab model with batch_size > 2 | drop to batch_size = 1 for baseline; smaller pruned models tolerate batch_size = 2–4 |

When in doubt: re-run the test suite, run the harness validation, and read the report markdowns.

---

## 11. Adapting to other base architectures

The reference pipeline is byte-level BPE + tied embeddings + multimodal. The most likely deltas for other targets:

- **SentencePiece (Llama-2, T5, etc.)**: not byte-level — the byte-fallback identification in `load_tokenizer_data` and the byte-level decoder in `prune.py` won't apply. SentencePiece tokens are unicode-natively; script classification works directly on the token string without byte decoding. The merge format and special-token handling are also different. This is a multi-day port; treat it as a separate project.

- **Untied embeddings (e.g., Llama-3.x)**: slicing/extending must update *both* input embedding and LM head independently. `surgery.py` already handles this (`tied=False` branch); verify on your model with the `_resolve_modules` and `data_ptr()` check.

- **Single-attention architectures** (Llama, Mistral, Qwen3-non-coder): no `linear_attn` layers to special-case. Drop `re:.*linear_attn.*` from the quantization `ignore` list. `autoawq` may work directly; try it before falling back to llm-compressor.

- **Smaller/larger models**: for ≤2B, drop `gradient_checkpointing` (memory unconstrained, faster without it). For ≥13B, increase grad-accum to keep effective batch size, and consider FSDP or tensor-parallel calibration across multiple GPUs.

---

## 12. The minimal recipe

If you've read this far and want the absolute shortest path from a vanilla HF model to a calibrated extended one:

```bash
# 0. Setup
uv venv .venv && source .venv/bin/activate && uv pip install -e .

# 1. Analysis (kill-the-premise check)
python experiments/yourmodel-yourdomain/scripts/01_build_and_analyze.py
# read reports/01_analysis.md; abort if <30% prunable

# 2. Prune + surgery
python experiments/yourmodel-yourdomain/scripts/02_prune.py
python experiments/yourmodel-yourdomain/scripts/03_surgery.py

# 3. Validate harness
python experiments/yourmodel-yourdomain/scripts/05_emission_harness_validate.py
# rate@1 should be ≥0.85; abort if not

# 4. Extension + init
python experiments/yourmodel-yourdomain/scripts/06_extend.py
python experiments/yourmodel-yourdomain/scripts/07_extend_surgery.py

# 5. Gate (the decision)
python experiments/yourmodel-yourdomain/scripts/08_zero_shot_gate.py
# read reports/08_gate.md; apply shape-aware verdict

# 6. Calibrate to step 75
python experiments/yourmodel-yourdomain/scripts/09_calibrate.py \
    --max-steps 75 --out-tag cal75

# 7. Done — model at checkpoints/ext10k-mergetree-cal75/final/
```

The total wall time is ~2 hours on a single 24 GB GPU. The deployment artifact is a self-contained checkpoint directory loadable with `AutoModelForCausalLM.from_pretrained(...)` and `AutoTokenizer.from_pretrained(...)`.

---

## 13. What to publish

If you reproduce this on your model and want to share the artifact, include in your release:

- The full pipeline reports (one markdown per phase)
- `reports/01_analysis.md` — your distribution's pruning budget
- `reports/08_gate.md` — your zero-shot gate measurement (defines the shape pattern you hit)
- `reports/11_cal100_curve.md` — your calibration saturation curve
- `reports/12_perplexity.md` — your before/after bits-per-character
- The final checkpoint (model + tokenizer in one HF-compatible dir)
- Your config knobs (which scripts you kept, what `N_NEW_MERGES` you used, what calibration step you stopped at)

That's enough for someone else to evaluate whether the framework is helping on your distribution and replicate the comparison.

---

*Companion documents: `PAPER.md` (research findings), `USAGE.md` (deployment instructions for the released artifact).*
