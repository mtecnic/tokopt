# Calibration saturation curve — cal100_curve

- base model: `ext10k-mergetree`
- held-out docs: 500, total tokens: 280,553, opportunities: 11,290

| label | rate@1 | rate@2 | rate@5 | hits@1 | misses@1 | div@1 |
|---|---:|---:|---:|---:|---:|---:|
| zero-shot | **0.000** | 0.497 | 0.863 | 0 | 7,960 | 3,302 |
| step25 | **0.740** | 0.912 | 0.984 | 6,064 | 2,131 | 3,067 |
| step50 | **0.822** | 0.940 | 0.990 | 6,908 | 1,491 | 2,863 |
| step75 | **0.854** | 0.956 | 0.991 | 7,256 | 1,245 | 2,761 |
| step100 | **0.838** | 0.948 | 0.990 | 7,222 | 1,399 | 2,641 |