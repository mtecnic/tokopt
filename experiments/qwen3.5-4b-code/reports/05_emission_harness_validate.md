# Phase 3 Emission Harness Validation — synthetic truth

## Setup

- sequences evaluated: 50
- opportunities found: **601**

## Per-k emission rate

| k | hits | misses | divergences | rate |
|---:|---:|---:|---:|---:|
| 1 | 393 | 6 | 202 | **0.985** |
| 2 | 471 | 2 | 128 | **0.996** |
| 5 | 548 | 2 | 51 | **0.996** |

## Extra

- synthetic_new_tokens: 13
- candidate_texts: ' return', ' print', ' def', ' self', ' None', ' import', ' for', ' if', ' in', ' range', '    ', '()', '():'
- expected_rate@1: >= 0.85 (these are tokens the model already knows; high rate validates harness mechanics)
- n_heldout_docs: 50
- total_heldout_tokens: 25735