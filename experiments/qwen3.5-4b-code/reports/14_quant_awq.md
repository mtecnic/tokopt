# Phase 8c — AWQ W4A16 quantization interaction

- held-out docs: 500, chars: 1,067,855
- quantizer: llm-compressor GPTQModifier W4A16

| model | BF16 bits/char | INT4 bits/char | Δ (quant cost) |
|---|---:|---:|---:|
| baseline    | 0.5183 | 0.5184 | **+0.0001** |
| calibrated  | 0.4942 | 0.4999 | **+0.0057** |

## Interaction verdict

- baseline quant cost:    `+0.0001` bits/char
- calibrated quant cost: `+0.0057` bits/char
- **interaction delta:    `+0.0056` bits/char**

If |interaction| is small (e.g., < 0.005), tokenizer modification does NOT
meaningfully change the model's susceptibility to weight quantization. The
paper §5.6 compositionality claim is supported.