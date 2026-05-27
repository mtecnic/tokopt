# Phase 5 — Zero-shot Emission Rate GATE

## Setup

- sequences evaluated: 500
- opportunities found: **11,262**

## Per-k emission rate

| k | hits | misses | divergences | rate |
|---:|---:|---:|---:|---:|
| 1 | 0 | 7,964 | 3,298 | **0.000** |
| 2 | 4,307 | 4,374 | 2,581 | **0.496** |
| 5 | 8,251 | 1,302 | 1,709 | **0.864** |

## Extra

- n_new_tokens_in_vocab: 7839
- n_new_with_decomp: 7839
- held_out_docs: 500
- total_held_out_tokens: 280553
- new_token_share_of_stream: 4.02%
- free_gen_ref_per_1k: 40.2
- held_out_NSL: 0.961
- verdict: STOP — return to Phase 4 candidate selection (rate@1 < 5%)