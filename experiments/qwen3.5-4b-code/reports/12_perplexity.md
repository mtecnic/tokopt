# Phase 8a — Perplexity head-to-head

- held-out docs: 500, total chars: 1,067,855
- bits/char is the tokenization-invariant metric — comparable across models.
- PPL_self is comparable only within same tokenizer.

| label | tokens | PPL_self | bits/char |
|---|---:|---:|---:|
| baseline | 292,721 | **3.724** | **0.5199** |
| pruned | 292,721 | **3.754** | **0.5231** |
| ext_zero | 282,486 | **7.939** | **0.7907** |
| ext_cal75 | 280,439 | **3.685** | **0.4942** |

## Comparison

- **pruned** vs baseline: Δbits/char = +0.0032, token-stream reduction = +0.00%
- **ext_zero** vs baseline: Δbits/char = +0.2708, token-stream reduction = +3.50%
- **ext_cal75** vs baseline: Δbits/char = -0.0257, token-stream reduction = +4.20%