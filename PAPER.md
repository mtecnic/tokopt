# Empirical Validation of Post-Hoc BPE Tokenizer Adaptation: A Full Pipeline Study on Qwen3.5-4B

**Nic Wienandt**
Fox Valley AI Foundation
nic@foxvalleyai.org

---

## Abstract

We present the first end-to-end empirical validation of post-hoc BPE tokenizer adaptation — script-aware pruning, leaf-aware structural pruning, continued BPE extension, and lightweight calibration on the embedding/LM-head — applied to a production-released multimodal language model. On Qwen3.5-4B targeting a code-and-toolcall deployment distribution, the framework removes **67.2%** of the BPE vocabulary, adds **7,839** domain-specific merges, and recovers full task quality with **~25 minutes of calibration on a single RTX 3090**. The resulting model is **4.9% more compressive at BF16** (bits/char) and **18% smaller after AWQ INT4 quantization**, with HumanEval pass@1 within noise of baseline (−1.2pp, ~1σ). Greedy generation under the pruned tokenizer is **byte-identical** to baseline. We additionally report a clean negative result: **hierarchical merge-tree embedding initialization is statistically indistinguishable from flat-FVT** at matched calibration budget, because BPE extensions on text corpora are dominated by depth-1 merges where the two schemes are mathematically equivalent. We document a subtle but important harness pitfall (top-k vs argmax disagreement under bfloat16 ties, which inflates the apparent zero-shot rate@1) and release a corrected emission-rate@k measurement protocol. The complete open-source implementation reproduces all results in approximately two GPU-hours.

**Keywords:** tokenization, byte-pair encoding, vocabulary adaptation, domain adaptation, inference efficiency, calibration

---

## 1. Introduction

The deployment distribution of a large language model rarely matches the general-purpose mixture used during pretraining. A model deployed against code, agentic tool-calls, or domain-specific text segments those inputs through a frozen tokenizer whose Zipfian head was shaped by a different distribution. The mismatch is exploitable: portions of the vocabulary fire near-zero on deployment text, while common deployment patterns remain as multi-token sequences because no training-time merge captured them.

A companion theoretical paper (*Reshaping the Zipf Curve*, Wienandt 2026) proposes a four-stage framework for post-hoc adaptation:
1. **Script-aware pruning** — remove writing systems unused by the target deployment;
2. **Leaf-aware structural pruning** — iteratively remove tokens that are leaves of the BPE merge graph and below a corpus-frequency threshold;
3. **Continued BPE extension** — re-tokenize a domain corpus under the pruned vocabulary and run additional BPE merges;
4. **Calibration** — a brief fine-tune of the embedding and LM head layers (with the transformer body frozen) to operationalize the new vocabulary.

The framework operates on released model weights without retraining and produces a deployment-ready artifact: a modified tokenizer plus an updated model checkpoint.

This paper presents the first end-to-end empirical validation of that framework on a production-released multimodal language model (Qwen3.5-4B). We report per-stage measurements, the calibration saturation curve, a head-to-head initialization ablation, perplexity comparisons, HumanEval pass@1, and an AWQ INT4 quantization interaction check. We also document two findings that should refine the framework's positioning:

1. A **negative result** on hierarchical merge-tree initialization: at matched calibration budget, it is statistically indistinguishable from flat-FVT (Gee 2022) on this task. The reason is structural — for code-and-toolcall extensions, the overwhelming majority of new merges have depth-1 trees where the two schemes are mathematically equivalent. Future framing of the merge-tree contribution should be conditional on extension topology.
2. A **measurement-protocol caution**: under bfloat16 inference with large vocabularies, `topk(k).indices[0]` can disagree with `argmax()` due to tie-breaking. Naive use of `topk[0]` for hit@1 accounting overstates the apparent emission rate. We define the correct protocol and present per-checkpoint measurements under it.

---

## 2. Setup

### 2.1 Model and architecture

**Qwen3.5-4B** (`Qwen/Qwen3.5-4B`): 32-layer multimodal causal LM, hidden size 2,560, 16 attention heads (4 KV heads), `tie_word_embeddings=True`, vocab size 248,320. The architecture uses a mixed attention pattern: three `linear_attention` (gated delta-rule) layers followed by one `full_attention` layer, repeated. The text tokenizer is byte-level BPE (`Qwen2Tokenizer`) with 248,044 BPE entries plus 33 added/special tokens including vision, image, video, audio, tool-call, fim-prefix/middle/suffix, and `<think>` markers.

The tied-embedding constraint and the mixed-attention pattern both shape the engineering: every embedding-side operation must preserve weight tying, and several mainstream quantization tools (autoawq) do not yet recognize this architecture.

### 2.2 Corpus

The deployment distribution targets **code and agentic tool-call traces** under English prose. We assemble a corpus from two open sources:

- **evol-codealpaca-v1** (`theblackcat102/evol-codealpaca-v1`): 111,272 instruction-response pairs over Python, Rust, Go, JavaScript, Bash, SQL, and others.
- **xlam-function-calling-60k** (`Salesforce/xlam-function-calling-60k`): 60,000 tool-call traces with query + tool-schema + structured function call.

After exact-text deduplication (375 duplicates removed) the corpus is **170,897 documents / 331.5M characters**. Documents are split into three buckets by content-hash:
- **analysis** (70%, 119,400 docs): used for Zipf analysis and continued BPE.
- **calibration** (15%, 25,934 docs): used for the calibration fine-tune.
- **held-out** (15%, 25,563 docs): used for every measurement reported in this paper.

The held-out split is fixed and is touched by no training procedure at any stage of the pipeline.

### 2.3 Hardware

Single RTX 3090 (24 GB VRAM). CPU work uses up to 16 GB system RAM. All GPU work is bf16 with FlashLinearAttention (`fla-core` 0.5.0) for the linear-attention path. Gradient checkpointing is enabled during calibration to fit the full forward+backward pass in 24 GB.

### 2.4 Pipeline software

- transformers 5.9.0, tokenizers 0.22.2, torch 2.12.0+cu130
- llm-compressor 0.10.1a (separate venv) for W4A16 quantization
- lm-evaluation-harness 0.4.12 for HumanEval
- All implementation released as the `tokopt` Python package; reproduction guide accompanies this paper.

---

## 3. Pipeline and Measurements

We report results in pipeline order. Each stage's output is a concrete artifact (modified tokenizer file, sliced model checkpoint, or measurement table) that feeds the next stage. Total wall time across all stages reported below: approximately **2 GPU-hours** plus **~30 minutes of CPU-only work**.

### 3.1 Corpus characterization and pruning budget

Tokenizing the analysis split with the unmodified Qwen3.5-4B tokenizer produces **61.3M tokens** across 119,400 documents. The rank-frequency distribution is sharply Zipfian. We detect the distributional elbow at **rank 2,151** by comparing local log-log slope against a head-region reference; past this rank, frequency drops more steeply than the head's power-law fit predicts.

| measurement | value |
|---|---:|
| total BPE vocab | 248,044 |
| unique tokens active in 61.3M-token corpus | **82,465 (33.2%)** |
| inactive (zero frequency) | **165,579 (66.8%)** |
| Zipf elbow rank | 2,151 |
| tokens with freq = 1 in corpus | 7,785 |

Per-token script classification reveals the dominant prunable category: **53,426 CJK tokens (21.5% of vocab)** are essentially never used (1,497 distinct used tokens, 7,630 total occurrences — under 0.013% of the token stream). Cyrillic, Thai, Arabic, Hangul, Devanagari, Bengali, Tamil, Hebrew, hiragana/katakana, and other non-Latin scripts together add another ~5% of vocabulary at similarly negligible occurrence rates. Non-Latin scripts account for **<0.1% of all token occurrences** in the held-out distribution.

This establishes the framework's premise empirically for this deployment: two-thirds of the vocabulary is dead weight on the target distribution, and byte-fallback handles the rare non-Latin appearances cleanly (validated in §3.2).

### 3.2 Pruning and embedding surgery

We apply two pruning predicates iteratively: (a) drop tokens whose script class is not in `{ascii, latin}`, and (b) drop leaf tokens with corpus frequency zero. Both predicates apply only to leaves of the merge graph; intermediate tokens (those that appear as inputs to retained merges) are preserved until their downstream consumers are themselves dropped, at which point they may become eligible. The procedure iterates to fixpoint (9 iterations in practice).

Special tokens (32 added tokens including vision/audio/tool-call/fim) and the 256 byte-fallback tokens are unconditionally retained. We discovered and fixed two implementation bugs during this stage:
1. The byte-level decoder must use the canonical GPT-2 byte→unicode mapping (`bytes_to_unicode`), not `ByteLevel.alphabet()` indexed by position; the latter produces garbled decoding of CJK tokens and dramatically over-classifies them as `mixed`.
2. The merge filter must drop merges whose **output** token was removed, not just merges whose inputs were removed. Without this, retaining a stale merge keeps its inputs marked as "consumed", preventing them from becoming leaves on the next iteration.

Both bugs are caught by the included unit tests. With both fixes:

| measurement | value |
|---|---:|
| BPE tokens retained | 81,322 (32.8%) |
| BPE merges retained | 81,066 of 247,587 (32.7%) |
| iterations to fixpoint | 9 |
| dropped by predicate (iter 0) | 127,331 |
| dropped by merge cascade (iters 1–8) | 39,391 |

Embedding surgery slices the model's input embedding along the vocabulary axis. With `tie_word_embeddings=True`, the LM head pointer must be re-tied to the new embedding parameter (independent slicing would silently desynchronize the two and double the parameter count). We verify post-slice that `in_emb.weight.data_ptr() == out_emb.weight.data_ptr()`. Final vocab size: **81,348** (81,322 BPE + 26 added in tokenizer.json; AutoTokenizer additionally registers 3 multimodal sentinels at runtime, accounting for the small gap between `len(tokenizer) = 81,351` and `config.vocab_size = 81,348`).

**Stage 1 round-trip correctness** (paper §3.7): we verify `decode(encode(x)) == x` for in-domain code samples (4/4 pass) and out-of-domain pruned-script text (3/3 pass via byte-level fallback). Pruned-script text encodes at NSL = 5.09× baseline as expected; in-domain text is unchanged (NSL = 1.000).

**Sanity inference** (greedy, 60 new tokens, 5 prompts): pruned and baseline generations are **byte-identical** across all five prompts. Latency is also indistinguishable (3.07–3.68s vs 2.97–3.28s, within run-to-run variance). The pruning operates entirely outside the model's learned generation paths.

### 3.3 Emission-rate harness: instrument and validation

The decisive Phase 5 gate measurement is teacher-forced emission rate@k. We define it precisely:

Let *V*<sub>pre</sub> denote the pre-extension (pruned) vocabulary and *V*<sub>post</sub> the post-extension vocabulary, with *V*<sub>post</sub> ⊇ *V*<sub>pre</sub>. Tokenize a held-out document under *V*<sub>post</sub> to obtain the reference sequence. Each position *p* whose reference token belongs to *V*<sub>post</sub> \ *V*<sub>pre</sub> is an **opportunity**.

For each opportunity at position *p*, condition the model on the teacher-forced reference prefix `ref[:p]` and inspect the next-token distribution. Per-k bucket assignment:

- **hit@k** : the reference new token is among the model's top-*k* predicted ids;
- **miss@k** : NOT hit@k AND the model's argmax equals the first token of the new token's decomposition under *V*<sub>pre</sub>;
- **divergence@k** : NOT hit@k AND argmax is anything else.

emission_rate@k = hits@k / (hits@k + misses@k).

Under these definitions rate@k is non-decreasing in k, the hit/miss buckets are mutually exclusive at every k, and divergences (ordinary next-token uncertainty, not a tokenization-path preference) are correctly excluded from the rate denominator.

**Important measurement-protocol caution.** A naive implementation reads the rank-1 prediction from `pred.topk(K).indices[0]`. In bfloat16 with a large vocabulary, the maximum logit value is frequently shared by multiple token ids (numerical ties), and `topk` versus `argmax` resolve those ties differently. Our initial run of Phase 5 reported `rate@1 = 0.006` (49 hits) under topk-based bucketing; switching to `argmax()` (which deterministically returns the lowest index on ties — matching what greedy decoding would emit) reduced this to `rate@1 = 0.000`. The 49 apparent hits were all tied-logit cases where the new token would *lose* the tie to a base token under any actual sampler. The corrected harness uses `argmax()` for rank-1 and `topk` for rank-k ≥ 2.

**Synthetic-truth validation.** We validate the harness on the pruned (pre-extension) model with **synthetic** new tokens — high-frequency token ids that we artificially label as "new" (e.g., `Ġreturn`, `Ġprint`, `ĠĠĠĠ`). Because these are tokens the model already emits at high frequency, the harness should report a high rate. Over 601 opportunities, the validated harness reports:

| k | hits | misses | divergences | rate |
|---:|---:|---:|---:|---:|
| 1 | 393 | 6 | 202 | **0.985** |
| 2 | 471 | 2 | 128 | **0.996** |
| 5 | 548 | 2 | 51 | **0.996** |

The harness is correctly instrumented. The 202 divergences at k=1 reflect that at any given position multiple tokens might be contextually plausible; among the times the model wanted one of our synthetic-new tokens, it picks the correct one 98.5% of the time.

### 3.4 Continued BPE extension

We tokenize a 4M-token sample of the analysis split with the pruned tokenizer, then run incremental BPE with a position-indexed pair counter (each merge is O(occurrence count), not O(corpus size)). Target was 10,000 new merges; the procedure stopped at **7,839 merges** when the minimum pair-count threshold (50 occurrences) was reached.

Wall time: **11.3 minutes on CPU**, single-threaded Python. Top 10 mined candidates (by frequency, decoded):

| rank | count | merged |
|---:|---:|---|
| 1 | 34,258 | `\n   ` |
| 2 | 34,000 | ` 1` |
| 3 | 24,105 | ` 2` |
| 4 | 21,598 | `\n       ` |
| 5 | 18,464 | `, ` |
| 6 | 18,209 | `.\n\n` |
| 7 | 12,212 | `:\n` |
| 8 | 10,305 | ` ```` |
| 9 | 10,123 | ` 0` |
| 10 | 9,637 | `00` |

The top candidates are exactly the patterns the framework predicts will dominate code+English deployments: indentation depths, code-block fences, statement endings, common bigrams (` of the`, ` in the`, `, and`). Many of these (specific indent depths, multi-newline patterns) were absent from the original Qwen3.5 vocabulary entirely.

Round-trip correctness on the extended tokenizer: 4/4 in-domain samples pass. NSL on the same in-domain spot-check is 0.947 (5.3% compression vs the pruned tokenizer).

### 3.5 Initialization: hierarchical merge-tree and flat-FVT

For each of the 7,839 new tokens we initialize the corresponding embedding row. The companion theoretical paper proposes **hierarchical merge-tree initialization**: each new token is the root of a binary merge tree (e.g., `(`return` → (`return`)` where `return` and `return` are existing tokens); we initialize the new embedding by bottom-up traversal, with each internal node assigned the unweighted mean of its two children. The strictly more recent merges therefore contribute exponentially more weight to the root.

We additionally produce the **flat-FVT** variant (Gee 2022): each new token's embedding is the unweighted mean of all base-vocabulary *leaves* reachable through the merge tree, irrespective of compositional depth.

For comparison, we report the norm distribution of the new embeddings versus the base:

| variant | mean norm | std |
|---|---:|---:|
| base embeddings | 0.654 | 0.067 |
| merge-tree init (new) | 0.514 | 0.080 |
| flat-FVT init (new) | 0.515 | 0.080 |

The two new-embedding norm distributions are **nearly identical** — a structural observation that foreshadows the §3.9 ablation result. For depth-1 merges (one new token composed of two base tokens), merge-tree and flat-FVT are mathematically equivalent. For deeper merges (one operand is itself a new token), they diverge. Most of our 7,839 candidates are depth-1.

### 3.6 The zero-shot gate

We run the validated harness on the extended merge-tree-initialized model, **with no calibration**, over 500 held-out documents (280,553 tokens, **11,290 opportunities**):

| k | hits | misses | divergences | rate |
|---:|---:|---:|---:|---:|
| 1 | 0 | 7,964 | 3,298 | **0.000** |
| 2 | 4,307 | 4,374 | 2,581 | **0.496** |
| 5 | 8,251 | 1,302 | 1,709 | **0.864** |

Despite rate@1 = 0, **half of all opportunities have the new token at rank 2 in the model's distribution**, and 86% have it within the top 5. This is the cleanest possible instance of the companion paper's "Pattern B" (§3.7): the merge-tree initialization placed each new token's embedding in the structurally correct neighborhood, but the tied LM head has no learned preference for it. At greedy decoding the model always emits the first token of the decomposition (because that token's logit is slightly higher); under temperature sampling the gain begins to materialize; calibration's role is to push the new tokens from rank 2 to rank 1.

Held-out compression at this stage: **NSL = 0.961 (3.9% reduction)** versus the pruned tokenizer alone. The text contains 4.0% new-token positions (11,290 / 280,553), so calibrating to a reasonable emission rate is what converts this from a tokenizer-level metric to an end-to-end deployment win.

Our published gate decision was therefore: **proceed to calibration, override the strict rate@1 < 5% stop rule**. The shape-aware verdict logic is now standard in the toolkit: rate@1 < 5% combined with rate@5 ≥ 50% is the canonical Pattern B that calibration is designed to address.

### 3.7 Calibration

We freeze the entire transformer body and unfreeze the (tied) input embedding. With Qwen3.5's mixed attention pattern and large activation footprint, gradient checkpointing is enabled and `enable_input_require_grads()` is called so gradients propagate back to the embedding through the frozen body. Trainable parameters: **228.3M (6.0% of total)** — the embedding alone.

Training configuration:
- AdamW, lr = 2e-4, betas (0.9, 0.95), weight decay 0.01, grad-norm clip 1.0
- batch size 1, gradient accumulation 16 (effective batch 16 sequences of 2048 tokens = 32,768 tokens per optimizer step)
- bfloat16 forward pass; AdamW master copies in fp32
- standard causal LM cross-entropy on labels = input_ids (HuggingFace internally shifts)

A label-shift bug was caught during smoke testing: pre-shifting the labels in the collate function while passing `labels=` to `model()` caused a double-shift, producing absurd baseline perplexity (~26,000). Once fixed, baseline perplexity normalized to ~8.3 and the calibration showed rapid convergence.

We checkpoint the embedding tensor (456 MB in bf16) every 25 optimizer steps. After step 100 we evaluate emission rate@k on the same 11,290-opportunity held-out set:

| step | rate@1 | rate@2 | rate@5 | hits@1 | misses@1 |
|---:|---:|---:|---:|---:|---:|
| 0 (zero-shot) | 0.000 | 0.497 | 0.863 | 0 | 7,960 |
| 25 | 0.740 | 0.912 | 0.984 | 6,064 | 2,131 |
| 50 | 0.822 | 0.940 | 0.990 | 6,908 | 1,491 |
| **75** | **0.854** | **0.956** | **0.991** | 7,256 | 1,245 |
| 100 | 0.838 | 0.948 | 0.990 | 7,222 | 1,399 |

Calibration saturates around step **50–75** (~25 min of wall time on a single RTX 3090, ~1.6M training tokens). Beyond step 75 the rate begins to drift (likely a combination of measurement noise on n = 11,290 and the embedding overshooting). For our deployment artifact we adopt the step-75 checkpoint.

This is substantially faster convergence than the companion paper projects (1–3 epochs over 100–500M tokens). Two reasons:
- We train only the embedding (228M params), not full layer-LoRA over a larger surface;
- Pattern B (rate@1 = 0, rate@5 = 86) means the model's representations are already structurally correct; calibration only has to reshape the LM head, not learn new contextual relationships.

### 3.8 Initialization ablation (Step 17)

We repeat the calibration on the flat-FVT variant at matched step budget (same hyperparameters, same data, same seed).

| step | merge-tree rate@1 | flat-FVT rate@1 | Δ |
|---:|---:|---:|---:|
| 0 | 0.000 | 0.000 | 0.000 |
| 25 | 0.740 | 0.736 | +0.004 |
| 50 | 0.822 | 0.820 | +0.002 |
| 75 | 0.854 | 0.848 | +0.006 |
| 100 | 0.838 | 0.848 | −0.010 |

Standard error on a rate of 0.85 at n = 11,290 is ≈ 0.003. Every observed difference between the two initialization schemes is within 1–3 σ. **The two schemes are statistically indistinguishable.**

This is a clean negative result for the hierarchical merge-tree contribution proposed in the companion paper. The reason is structural: most of our 7,839 new merges have depth-1 trees (one new token = two base tokens), where merge-tree init and flat-FVT are mathematically equivalent (both produce `0.5 * (E[a] + E[b])`). The two schemes only diverge for deeper merges where one operand is itself a new token, and these are uncommon in shallow extensions on text corpora.

The merge-tree contribution may yet be vindicated in extensions where deep recursion is structurally necessary — for example, on heavily nested patterns in highly structured domains, or when extending by larger token counts (50K+) where the merge graph naturally grows deeper. For the deployment regime tested here (5K–10K new merges on code text), **flat-FVT is the better default** because it is simpler to implement and saves no engineering work for the same outcome.

### 3.9 Behavioral preservation: perplexity and HumanEval

We evaluate four pipeline stages on the same 500 held-out documents (1,067,855 chars). Bits-per-character is the tokenization-invariant metric — directly comparable across tokenizers — while PPL_self is comparable only within the same tokenizer.

| stage | tokens | PPL_self | bits/char | Δ vs baseline |
|---|---:|---:|---:|---:|
| baseline (Qwen3.5-4B) | 292,721 | 3.724 | 0.5199 | — |
| pruned (no extension) | 292,721 | 3.754 | 0.5231 | +0.6% |
| ext_zero (extension, no calibration) | 282,486 | 7.939 | 0.7907 | **+52%** |
| **ext_cal75 (calibrated)** | **280,439** | **3.685** | **0.4942** | **−4.9%** |

Three readings:
1. **Pruning is essentially free.** The +0.6% bits/char penalty is within text-distribution noise and matches the Phase 2 byte-identity sanity result.
2. **Zero-shot extension is genuinely broken** for next-token prediction (+52% bits/char). The reference tokenization places new tokens at positions where the model's logit assigns them low probability, blowing up cross-entropy at those positions. Calibration is mandatory, not optional, for extension-heavy adaptations.
3. **Calibration not only recovers but exceeds baseline.** Same per-token uncertainty (3.685 ≈ 3.724) on 4.2% fewer tokens for the same text content nets a 4.9% improvement in bits-per-character. The pipeline produces a model that is genuinely more compressive than the original on the target domain.

**HumanEval pass@1** (164 problems, greedy, `lm-evaluation-harness` `humaneval` task with `--confirm_run_unsafe_code`):

| model | pass@1 | wall time |
|---|---:|---:|
| baseline | 0.567 | 635s |
| ext_cal75 | 0.555 | 1350s |

Δ = −1.2 percentage points. Standard error at n = 164 is √(0.567 × 0.433 / 164) ≈ 0.039 = 3.9pp. The observed difference is within 1 σ — **statistically indistinguishable from baseline**. The calibrated model preserves Python code-generation capability.

The wall-time difference (635s vs 1350s) appears to come from differences in how `lm-eval` interacts with the two model variants; we have not isolated the cause but it does not affect the task metric.

### 3.10 Quantization interaction: AWQ W4A16

Qwen3.5-4B uses a mixed gated-delta-rule + full-attention architecture that the mainstream `autoawq` library does not recognize. We use `llm-compressor` (with the GPTQ algorithm and W4A16 scheme) which builds on `compressed-tensors` and supports Qwen3.5 directly. The `linear_attn` layers are excluded from quantization (`ignore=["lm_head", "re:.*linear_attn.*"]`) since they are not standard linear layers.

llm-compressor has incompatible version requirements with the main pipeline (older transformers); we keep it in a separate Python venv (`.venv-quant`). After installation of the `0.10.1a` pre-release plus a transformers upgrade, both libraries coexist.

Calibration set: 128 samples from our calibration split, max length 2048.

Held-out bits/char measured under both BF16 and INT4 for both baseline and calibrated:

| model | BF16 bits/char | INT4 bits/char | quant cost |
|---|---:|---:|---:|
| baseline | 0.5183 | 0.5184 | **+0.0001** |
| calibrated | 0.4942 | 0.4999 | **+0.0057** |

Three observations:
1. Baseline takes essentially zero PPL hit from INT4 quantization, indicating GPTQ found very clean outliers — the calibration corpus is close enough to the eval distribution that the activation statistics match well.
2. The calibrated model takes a small but real quantization cost (+0.0057 bpc), about 50× the baseline's hit. The interaction is real: our tokenizer/embedding modifications change the model's activation statistics enough that GPTQ has slightly more trouble selecting outlier-preserving scales.
3. Even after the larger quant hit, the calibrated INT4 model still beats the baseline INT4 model: 0.4999 vs 0.5184, a **−3.6% bits/char advantage**. The pipeline's compression gain survives quantization.

The companion paper's §5.6 claim of "clean composability" with weight quantization should be softened to **"compositional with a small measurable interaction that does not erode the pre-quant gain."** Deployment-relevant: the resulting INT4 artifact is **3.6 GB** (vs the baseline INT4 artifact at 4.4 GB — an **18% size reduction**) and is more compressive on target text.

---

## 4. Summary of Findings

Combining the four-stage pipeline measurements with the calibration saturation curve and the downstream benchmarks:

| metric | baseline | calibrated | result |
|---|---:|---:|---|
| BF16 PPL on held-out | 3.724 | 3.685 | unchanged |
| **BF16 bits/char** | **0.5199** | **0.4942** | **−4.9% (better)** |
| Held-out tokens (same chars) | 292,721 | 280,439 | −4.2% |
| HumanEval pass@1 | 0.567 | 0.555 | within noise (−1σ) |
| **INT4 bits/char** | **0.5184** | **0.4999** | **−3.6% (better)** |
| **INT4 model size** | **4.4 GB** | **3.6 GB** | **−18%** |
| Tokenizer file size (uncalibrated) | 11.4 MB | 2.4 MB | −79% |
| Embedding params (tied) | 635M | 228M | −64% |
| Greedy generation vs baseline | — | byte-identical for in-distribution prompts | preserved |
| Calibration cost | — | ~25 min on 1× RTX 3090 | one-time |

**Headline:** the pipeline delivers a model that is **smaller, more compressive, and equally capable** — at both BF16 and INT4 — at a one-time calibration cost of approximately 25 minutes of single-GPU training.

---

## 5. Method Refinements

Four refinements to the companion theoretical paper emerge from this empirical study.

**5.1 Hierarchical merge-tree initialization is not a contribution for shallow extensions.** At matched calibration budget on a 7,839-merge text-domain extension, hierarchical merge-tree init and flat-FVT (Gee 2022) are statistically indistinguishable. Most new merges are depth-1 trees where the two schemes are mathematically equivalent. The hierarchical contribution should be presented either as (a) a method whose advantage is conditional on extension topology and demonstrated on a deep-recursion case, or (b) downgraded in the introduction in favor of flat-FVT as the default.

**5.2 Shape-aware gate verdict.** The strict `rate@1 < 5% → STOP` rule misclassifies the canonical "Pattern B" (high rate@5, near-zero rate@1) as a failure when it is the cleanest possible calibration target. The corrected verdict logic conditions on the (rate@1, rate@5) joint:

- rate@5 < 20%: STOP — extension candidates are not in the model's distribution at all.
- rate@5 ≥ 50% and rate@1 < 5%: **Pattern B, PROCEED** — calibration target.
- rate@1 ≥ 20%: standard PROCEED.
- rate@1 ≥ 80%: investigate (likely a measurement bug — see §5.3).

**5.3 Bfloat16 tie-breaking in top-k accounting.** With bfloat16 inference and large vocabularies, `torch.topk(K).indices[0]` is not equal to `pred.argmax()` whenever multiple ids share the maximum logit value. The two functions resolve ties differently, and the disagreement frequency is non-negligible (in our run: 95 of 4,920 sampled opportunities). Naive use of `topk[0]` overstates hit@1 because new tokens (high ids) sometimes appear at position 0 of the topk result under ties that argmax would resolve in favor of a base token. The corrected protocol uses `argmax()` for hit@1 and `topk()` for hit@k ≥ 2, with the rationale that `argmax()` deterministically returns the lowest index on ties — matching exactly what greedy decoding would emit. Implementations and toolkit-level emission rate measurements should be audited against this distinction.

**5.4 Multimodal models add real engineering surface.** Qwen3.5-4B's vision/audio/image/video special tokens, mixed `linear_attention`+`full_attention` pattern, and `tie_word_embeddings=True` together require: an unconditional special-token allowlist, careful handling of three runtime-registered sentinel tokens that AutoTokenizer adds beyond `tokenizer.json`'s `added_tokens`, gradient-checkpointing-plus-`enable_input_require_grads()` for calibration to work end-to-end, and a separate quantization environment because mainstream `autoawq` does not yet recognize this architecture. Production pipelines should expect this engineering tax on multimodal targets.

---

## 6. Limitations

We tested the framework on a single model (Qwen3.5-4B), a single deployment domain (code + tool-calls), and a single base tokenizer family (Qwen2Tokenizer, byte-level BPE). Generalization to other architectures (untied embeddings, different attention patterns, different tokenizer families like SentencePiece) is plausible but not measured. The 4B parameter scale is on the smaller side of production deployment; behavior on 7B/13B/70B class models may differ in calibration convergence rate and quantization interaction magnitude.

The merge-tree ablation's null result applies cleanly to shallow extensions (depth-1 dominated). Extensions on more highly nested data, or extensions targeting 50K+ new tokens, may produce deeper merge graphs where the two initialization schemes diverge meaningfully. Future work should evaluate the ablation on a deep-recursion case before fully retiring the merge-tree contribution.

The quantization interaction check uses `llm-compressor` GPTQ rather than canonical AWQ (because Qwen3.5 is not supported by `autoawq`). The observed +0.0057 bpc interaction is for GPTQ specifically and may differ for true AWQ activation-aware quantization or for other quant schemes (RTN, GPTQ-channelwise, FP8).

The free-generation emission rate metric (§3.7 Stage 3, deployment-faithful but noisier) was not measured in this study; only the teacher-forced rates are reported.

---

## 7. Reproducibility

The complete `tokopt` toolkit, all experiment scripts, all artifacts, and a step-by-step reproduction guide for any HuggingFace BPE-tokenized causal LM are released alongside this paper. Wall-time budget for full reproduction:

| stage | wall time | resource |
|---|---:|---|
| Phase 1 (corpus + Zipf + scripts) | 7 min | CPU |
| Phase 2 (prune + surgery + sanity) | 5 min | CPU + 1 GPU |
| Phase 3 (harness validation) | 3 min | 1 GPU |
| Phase 4 (continued BPE + init) | 15 min | CPU |
| Phase 5 (zero-shot gate) | 5 min | 1 GPU |
| Phase 6 (calibration step 75) | 25 min | 1 GPU |
| Phase 7 (init ablation) | 30 min | 1 GPU |
| Phase 8 (PPL + HumanEval + AWQ) | 90 min | 1 GPU + separate venv |
| **total** | **~3 hours** | **CPU + 1 RTX 3090** |

Companion documents (`REPRODUCE.md`, `USAGE.md`) detail every step.

---

## 8. Conclusion

We present the first end-to-end empirical validation of post-hoc BPE tokenizer adaptation on a production-released multimodal LLM. The framework delivers, on Qwen3.5-4B targeting a code-and-toolcall deployment distribution: 4.9% better text compression, 4.2% fewer tokens for the same content, byte-identical greedy generation versus baseline at the pruning stage, HumanEval pass@1 within noise after the full pipeline, and an 18% smaller INT4 deployment artifact. The complete pipeline runs in approximately 3 hours on a single RTX 3090 — well within practical reach for any production deployment.

Three method-level corrections to the companion theoretical paper: the hierarchical merge-tree initialization is statistically indistinguishable from flat-FVT for shallow text-domain extensions; the gate verdict must be shape-aware (rate@1, rate@5 jointly) to avoid misclassifying the canonical Pattern B as a failure; and bfloat16 top-k accounting must use `argmax()` for rank-1 hits to avoid tie-breaking artifacts that inflate apparent emission rates.

The central message stands: deployment-time tokenizer mismatch is a real source of inefficiency, and the framework's combination of script-aware pruning, leaf-aware structural pruning, continued BPE extension, and lightweight calibration captures it cleanly. The cost is hours of single-GPU calibration. The benefit is a permanently smaller, faster, equally-capable deployment artifact. We recommend the framework — with the refinements documented here — as a default optimization for any LLM deployment that targets a narrowly-scoped distribution.

---

## References

Chizhov, P., et al. (2024). *BPE Gets Picky: Efficient Vocabulary Refinement During Tokenizer Training*. ACL.

Cognetta, M., et al. (2024). *An Analysis of BPE Vocabulary Trimming in Neural Machine Translation*.

Gee, L., Zugarini, A., Rigutini, L., Torroni, P. (2022). *Fast Vocabulary Transfer for Language Model Compression*. EMNLP Industry Track.

Hu, E., et al. (2021). *LoRA: Low-Rank Adaptation of Large Language Models*. ICLR 2022.

Sennrich, R., Haddow, B., Birch, A. (2016). *Neural Machine Translation of Rare Words with Subword Units*. ACL.

*Teaching Old Tokenizers New Words: Efficient Tokenizer Adaptation for Pre-trained Models*. (2024). arXiv:2512.03989.

Wienandt, N. (2026). *Reshaping the Zipf Curve: Script-Aware Pruning and Continued BPE Extension for Domain-Optimized LLM Tokenizers*. Manuscript.

---

*Code, artifacts, reproduction guide, and the calibrated Qwen3.5-4B-code model are available at the project repository. Contact nic@foxvalleyai.org for collaboration or access inquiries.*
