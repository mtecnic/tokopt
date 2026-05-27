# Phase 4a Extension Report — Qwen3.5-4B code

## Setup

- corpus token budget for BPE: 4,000,000
- target new merges: 10,000
- min pair count: 50
- base (pruned) vocab: 81,351

## Results

- new merges added: **7,839**
- final vocab (BPE only): **89,190** (7,839 added)
- last merge count (freq): 49
- BPE wall time: 676.1s
- diagnostics: {'skipped_existing': 14, 'skipped_low_count': 1}

## Compression spot-check (in-domain text)

- NSL (ext / pruned): **0.947** (closer to 0 = more compression)
- per-sample base lens: [44, 20, 15, 15]
- per-sample ext lens: [41, 20, 13, 15]
- round-trip OK: True

## First 30 new tokens (decoded)

1. `'\n   '`
2. `' 1'`
3. `' 2'`
4. `'\n       '`
5. `'.\n\n'`
6. `', '`
7. `':\n'`
8. `'\n```'`
9. `' 0'`
10. `'00'`
11. `' of the'`
12. `'\n           '`
13. `':\n\n'`
14. `' 3'`
15. `' in the'`
16. `', and'`
17. `'0.'`
18. `'```\n\n'`
19. `'.0'`
20. `'\n\n```'`
21. `'.5'`
22. `'3.'`
23. `'2.'`
24. `')\n'`
25. `'1.'`
26. `'5.'`
27. `'10'`
28. `' {\n'`
29. `'1,'`
30. `'4.'`

## Next

- 07_extend_surgery.py: apply merge-tree init (and flat-FVT baseline)
  to produce two extended model checkpoints.
- Then 08_zero_shot_gate.py runs the harness on the merge-tree variant
  for the Phase 5 GO/NO-GO gate.
