# Phase 2a Prune Report — Qwen/Qwen3.5-4B

## Config

- keep scripts: `['ascii', 'latin']`
- frequency threshold: drop tokens with corpus freq ≤ 0
- byte-fallback (256 tokens) and 14 special tokens always retained

## Results

- original vocab: **248,044**
- kept: **81,322** (32.8%)
- dropped: **166,722** (67.2%)
- merges retained: **81,066** of 247,587 (32.7%)
- prune iterations: 9
- drop reasons: {'by_predicate': 127331, 'merge_dependent': 39391}

## Round-trip correctness

- in-domain samples passed: 4/4
- out-of-domain (pruned-script) samples passed: 3/3
- total failures: **0**

## Compression spot-check (NSL = new/base sequence length)

- in-domain NSL: **1.000**  (per-sample: base=[13, 14, 17, 9], new=[13, 14, 17, 9])
- pruned-script NSL: **5.091**  (per-sample: base=[2, 4, 5], new=[12, 19, 25])

Pruned-script NSL should be much higher than 1 (byte-fallback inflates length).
In-domain NSL should be ~1.0 (pruning alone removes unused tokens; doesn't compress).

## Next

- 03_surgery_and_sanity.py: slice embedding + LM head, save model, sanity inference.