# Emission rate — smoketest

## Setup

- sequences evaluated: 200
- opportunities found: **4,920**

## Per-k emission rate

| k | hits | misses | divergences | rate |
|---:|---:|---:|---:|---:|
| 1 | 1,689 | 1,538 | 1,693 | **0.523** |
| 2 | 2,885 | 795 | 1,240 | **0.784** |
| 5 | 4,062 | 238 | 620 | **0.945** |

## Extra

- src: experiments/qwen3.5-4b-code/checkpoints/ext10k-mergetree-smoketest/final
- n_docs: 200
- total_tokens: 115196
- opportunities: 4931