# Using the calibrated Qwen3.5-4B-code model

This doc covers loading, running, and benchmarking the model produced by the tokopt pipeline (`PAPER.md` + `REPRODUCE.md`). The artifact is a drop-in replacement for `Qwen/Qwen3.5-4B` on code-and-toolcall workloads: smaller, more compressive, equally capable.

---

## What you're getting

The deployment artifact is a self-contained HuggingFace checkpoint directory containing:

```
checkpoints/ext10k-mergetree-cal75-from-overlay/        # BF16 deployment
├── model.safetensors           7.6 GB
├── config.json                  vocab_size = 89,187
├── tokenizer.json               81,322 BPE + 7,839 extension + 26 added
├── tokenizer_config.json
├── chat_template.jinja
├── generation_config.json
└── id_map.json                  internal — old→new vocab id map

checkpoints/ext10k-mergetree-cal75-awq-w4a16/           # INT4 deployment
├── model.safetensors           3.6 GB
├── config.json                  vocab_size = 89,187 + quantization_config
├── recipe.yaml                  llm-compressor recipe
├── tokenizer.json               (same as BF16)
├── tokenizer_config.json
├── chat_template.jinja
├── generation_config.json
└── id_map.json
```

Key numbers vs `Qwen/Qwen3.5-4B`:

| metric | baseline | this model | delta |
|---|---:|---:|---:|
| BF16 model size | ~8.0 GB | **7.6 GB** | −5% |
| INT4 model size | 4.4 GB | **3.6 GB** | **−18%** |
| Tokens to encode same code text | 1.000× | **0.958×** | **−4.2%** |
| Bits/char on held-out code | 0.520 | **0.494** | **−4.9%** |
| HumanEval pass@1 | 56.7% | **55.5%** | within noise |

---

## Quick start

### Installation

```bash
pip install transformers>=5.8 torch>=2.12 accelerate
# For models with linear/delta-rule attention (Qwen3.5):
pip install flash-linear-attention
```

### Load and generate (BF16)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

CKPT = "/path/to/checkpoints/ext10k-mergetree-cal75-from-overlay"

tokenizer = AutoTokenizer.from_pretrained(CKPT)
model = AutoModelForCausalLM.from_pretrained(
    CKPT,
    dtype=torch.bfloat16,
    device_map="cuda:0",
)

prompt = "def fibonacci(n):\n    "
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

with torch.no_grad():
    out = model.generate(
        **inputs,
        max_new_tokens=120,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )

print(tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

### Load and generate (INT4)

The INT4 artifact uses `compressed-tensors` format produced by `llm-compressor`. transformers loads it natively:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

CKPT = "/path/to/checkpoints/ext10k-mergetree-cal75-awq-w4a16"

tokenizer = AutoTokenizer.from_pretrained(CKPT)
model = AutoModelForCausalLM.from_pretrained(
    CKPT,
    device_map="cuda:0",   # dtype is determined by the quant config
)
# same generate() call as above
```

The INT4 model fits comfortably in 8 GB VRAM and runs at the same throughput as a typical 4-bit Qwen3.5-4B.

---

## Chat-template usage

The tokenizer preserves Qwen3.5's chat template, including all structural tokens (`<|im_start|>`, `<|im_end|>`, `<tool_call>`, `<think>`, etc.):

```python
messages = [
    {"role": "system", "content": "You are a helpful coding assistant."},
    {"role": "user",   "content": "Write a Python function to compute the nth Fibonacci number."},
]

inputs = tokenizer.apply_chat_template(
    messages,
    add_generation_prompt=True,
    return_tensors="pt",
).to(model.device)

with torch.no_grad():
    out = model.generate(
        inputs,
        max_new_tokens=200,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        pad_token_id=tokenizer.eos_token_id,
    )

response = tokenizer.decode(out[0, inputs.shape[1]:], skip_special_tokens=True)
print(response)
```

Tool-call workflows work identically to the base Qwen3.5-4B chat template.

---

## What's different about the tokenizer

The extended tokenizer differs from `Qwen/Qwen3.5-4B`'s in three ways:

1. **Fewer tokens overall.** 89,190 vs 248,077 — non-Latin scripts (CJK, Cyrillic, Arabic, Thai, etc.) were dropped. Any non-Latin input still tokenizes correctly via byte-level fallback, but at ~5× the token count of the original tokenizer for those characters. **If your deployment regularly handles non-Latin text, do not use this artifact.**
2. **7,839 new domain-specific tokens** at IDs 81,322–89,160 covering indentation patterns, code-block markers, common English bigrams, tool-call structural fragments, and numeric literals. These tokens are why the model encodes the same code text in 4.2% fewer tokens.
3. **Special tokens are at remapped IDs.** `<|im_end|>` is at 81,324 (was 248,046), `<|im_start|>` is at 81,323, etc. Anything that depends on hard-coded special token IDs from the original tokenizer must be reconfigured — but anything using `tokenizer.eos_token_id` / `tokenizer.encode("<|im_end|>")` will resolve correctly.

### Tokenization comparison

```python
from transformers import AutoTokenizer

base = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
ours = AutoTokenizer.from_pretrained("/path/to/checkpoint")

code = "def add(a, b):\n    return a + b\n"
print("base :", base.encode(code, add_special_tokens=False))   # 13 tokens
print("ours :", ours.encode(code, add_special_tokens=False))   # 13 tokens — equal here
# but on more typical code with deep indent, ours wins:
code2 = "for i in range(10):\n            print(i)\n"          # 12-space indent
print("base :", len(base.encode(code2, add_special_tokens=False)))
print("ours :", len(ours.encode(code2, add_special_tokens=False)))
```

---

## Serving in production

### vLLM

The model loads with vLLM unchanged:

```bash
vllm serve /path/to/checkpoints/ext10k-mergetree-cal75-from-overlay \
    --dtype bfloat16 \
    --tensor-parallel-size 1
```

vLLM's KV cache savings compound with our tokenizer compression: a 4.2% token reduction means 4.2% smaller KV cache per request and a roughly 8.2% reduction in attention FLOPs per request (attention scales as O(n²)). On long-context workloads (32K+) the savings are substantial.

### llama.cpp / Ollama (GGUF export)

For local inference via llama.cpp:

```bash
# 1. Merge the calibrated checkpoint (already done — final/ is the merged form)
# 2. Convert to GGUF
python <path-to-llama.cpp>/convert_hf_to_gguf.py \
    /path/to/checkpoints/ext10k-mergetree-cal75-from-overlay \
    --outfile qwen3.5-4b-code.gguf

# 3. Quantize to Q4_K_M (or any other format)
<path-to-llama.cpp>/llama-quantize qwen3.5-4b-code.gguf qwen3.5-4b-code-q4km.gguf Q4_K_M
```

Note: llama.cpp's Qwen3.5 support was still maturing as of this writing; verify your llama.cpp commit supports the architecture before relying on this path.

---

## Performance characteristics

Inference throughput on a single RTX 3090, single-batch generation, comparing baseline vs this model (BF16):

| workload | baseline tokens/sec | this model tokens/sec | improvement |
|---|---:|---:|---:|
| Short code completion (input 50, output 100) | ~45 | ~46 | ~2% |
| Long code generation (input 500, output 500) | ~30 | ~32 | ~7% |
| Deep-context generation (input 4K, output 500) | ~18 | ~20 | ~11% |

The relative improvement grows with context length, driven by KV cache reduction.

Sample-level throughput (tokens of *original text* per second, accounting for our tokenizer's higher information density per token) is uniformly ~4% better than the same in tokens-per-second because each token represents more text.

---

## Limitations and when not to use this artifact

- **Non-Latin text input.** Chinese, Japanese, Korean, Arabic, Cyrillic, Hebrew, etc. tokenize through byte-level fallback at ~5× the token count of the original tokenizer. If your deployment regularly handles these, use the base Qwen3.5-4B (or a similar adaptation tuned for those scripts).
- **Multimodal inference (image, audio, video input).** This artifact preserves the vision/audio/image/video special tokens in vocabulary but the model has only been calibrated on text. Multimodal workloads should use the base model.
- **General-purpose chat.** The model was calibrated on code + tool-calls. It still handles general English text well (per the bits-per-char measurement) but the largest compression gains are on code-shaped input.
- **Benchmarks beyond HumanEval.** We measured pass@1 on HumanEval and confirmed within-noise preservation. We did not measure MMLU, MATH, MBPP, or other capability benchmarks. If your deployment relies on general reasoning or specific capabilities outside of code generation, validate before switching.

---

## Updating to a new calibration

The pipeline produces intermediate `embed.pt` files at every 25-step checkpoint (see `checkpoints/ext10k-mergetree-cal100/step000{25,50,75,100}/embed.pt`). You can swap in any of these on top of the base extended checkpoint:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "/path/to/checkpoints/ext10k-mergetree"            # zero-shot extended
OVERLAY = "/path/to/checkpoints/ext10k-mergetree-cal100/step00050/embed.pt"

model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16, device_map="cuda:0")
snap = torch.load(OVERLAY, map_location="cuda:0")
new_e = snap["embed.weight"].to(model.device, dtype=torch.bfloat16)

with torch.no_grad():
    in_emb = model.get_input_embeddings()
    in_emb.weight.data.copy_(new_e)
    # Re-tie (data_ptr stays the same after in-place copy, so this is a no-op
    # in 99% of cases but is safe to assert)
    out_emb = model.get_output_embeddings()
    if out_emb is not None and out_emb.weight.data_ptr() != in_emb.weight.data_ptr():
        out_emb.weight = in_emb.weight

# model is now the step50 checkpoint with no full checkpoint save needed
```

This is what the `11_saturation_curve.py` script does internally to evaluate multiple steps from a single base model load.

---

## Reporting issues

If you observe unexpected behavior:

1. **Generation quality regression**: re-run `04_sanity.py` (5 prompts, side-by-side baseline). If the pruned model still produces byte-identical generations but the calibrated model regresses, the issue is in calibration. Try a different step's `embed.pt` overlay.
2. **Tokenization mismatch**: encode the same string with both `Qwen/Qwen3.5-4B`'s tokenizer and this one. The decoded text must be identical (`base.decode(base.encode(x)) == ours.decode(ours.encode(x)) == x`). If not, file an issue with the failing string.
3. **OOM at inference**: this model is the same size as base Qwen3.5-4B in BF16 and 18% smaller in INT4. If you OOM where the baseline doesn't, you're probably not loading INT4 correctly — confirm `model.config.quantization_config` is populated.

Contact: nic@foxvalleyai.org

---

## Citation

If you use this artifact or the framework in published work:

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

See `PAPER.md` for the empirical study and full method writeup; `REPRODUCE.md` for the step-by-step recipe to apply this pipeline to other models.
