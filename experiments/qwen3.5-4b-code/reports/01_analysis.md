# Phase 1 Analysis Report — Qwen/Qwen3.5-4B

## Corpus

- analysis tokens: **61,313,846**
- unique tokens active: **82,465** (33.2% of 248,077)
- sources: {'evol-codealpaca': 111272, 'xlam-fc-60k': 59625}
- documents: 170,897 (post-dedup)
- duplicates dropped: 375

## Zipf structure

- elbow rank: **2,151**
- vocabulary past elbow: **245,926** (99.1%)
- tokens with freq=1 in corpus: 7,785
- top-10 most frequent token ids: [328, 198, 763, 13, 11, 279, 220, 16, 17, 15]

## Script breakdown (full vocabulary)

| script | count | % of vocab |
|---|---:|---:|
| `ascii` | 127,819 | 51.5% |
| `cjk` | 53,426 | 21.5% |
| `mixed` | 28,897 | 11.6% |
| `latin` | 14,386 | 5.8% |
| `cyrillic` | 5,744 | 2.3% |
| `thai` | 4,653 | 1.9% |
| `arabic` | 2,835 | 1.1% |
| `hangul` | 2,727 | 1.1% |
| `other` | 2,257 | 0.9% |
| `hiragana` | 1,725 | 0.7% |
| `katakana` | 1,491 | 0.6% |
| `greek` | 823 | 0.3% |
| `devanagari` | 469 | 0.2% |
| `bengali` | 308 | 0.1% |
| `hebrew` | 293 | 0.1% |
| `tamil` | 190 | 0.1% |
| `box` | 19 | 0.0% |
| `math` | 15 | 0.0% |

## Script breakdown (tokens actually seen in corpus)

| script | distinct used | total occurrences |
|---|---:|---:|
| `ascii` | 78,720 | 61,255,181 |
| `other` | 448 | 22,544 |
| `mixed` | 437 | 14,206 |
| `latin` | 728 | 10,215 |
| `cjk` | 1,497 | 7,630 |
| `greek` | 102 | 1,232 |
| `cyrillic` | 202 | 534 |
| `devanagari` | 67 | 451 |
| `box` | 11 | 434 |
| `hebrew` | 24 | 420 |
| `math` | 8 | 315 |
| `arabic` | 62 | 285 |
| `tamil` | 46 | 195 |
| `hiragana` | 38 | 84 |
| `katakana` | 24 | 35 |
| `thai` | 23 | 33 |
| `bengali` | 19 | 31 |
| `hangul` | 9 | 21 |

## Pruning budget proposal

- keep scripts: `['ascii', 'latin']`
- drop by script: ~**105,872** tokens (42.7%)
- drop by Zipf elbow: ~**245,926** tokens (99.1%)
- estimated post-prune vocab: ~**142,205** (script only) / **2,151** (combined upper bound)

## Next

- If `drop_by_script + drop_by_elbow` exceeds ~30% of vocabulary,
  proceed to Phase 2 (pruning + surgery).
- If less, the framework's compression ceiling for this distribution
  is lower than projected; reconsider corpus or domain scope.
