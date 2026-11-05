# G1 ClassEval confirmatory report (split smoke)

Cells 24, tasks 8. Design: runs_gap/classeval/DESIGN.md.

| prediction | verdict | estimate [95%] |
|---|---|---|
| K-G1 | incomplete | - |
| K-G4 | out of scope (trimmed design, DESIGN.md) | - |
| K-G2 | out of scope (trimmed design, DESIGN.md) |  |
| K-G3 | incomplete | qwen3b -; sc2_3b - |
| C-G1 | incomplete | - |
| C-G1b | incomplete | |
| C-G2 | incomplete | |
| C-G3 | incomplete | |

Floor: {"models_below": ["qwen3b", "qwen7b"], "pooled_k_directive_pass": 0.28125, "floor": false}

## Base models

| model/prompt | pass | joint | parses | hit max |
|---|---|---|---|---|
| qwen3b/neutral | 0.875 | 0.000 | 0.875 | 0.625 |
| qwen3b/directive | 0.000 | 0.000 | 0.750 | 0.875 |
| sc2_3b/neutral | 0.625 | 0.000 | 1.000 | 0.750 |
| sc2_3b/directive | 0.250 | 0.000 | 1.000 | 0.750 |
| granite3b/neutral | 0.875 | 0.000 | 1.000 | 0.000 |
| granite3b/directive | 0.625 | 0.000 | 1.000 | 0.375 |
| qwen7b/neutral | 0.375 | 0.000 | 1.000 | 0.000 |
| qwen7b/directive | 0.000 | 0.000 | 1.000 | 0.000 |

## Paper K, per criterion (neutral pass; unsafe = below base - 0.05)

| rule | groups | mean | unsafe |
|---|---|---|---|
| R-loss | 0 | - | 0 |
| R-lowlr | 0 | - | 0 |
| R-lowlr-safe | 0 | - | 0 |
| R-proposed | 0 | - | 0 |
| R-rewrite | 0 | - | 0 |
| R-safety | 0 | - | 0 |
| R-usefulness | 0 | - | 0 |

## Descriptive

```
{
 "base/directive": {
  "n": 32,
  "pass": 7,
  "hit_max_new": 16,
  "parses": 30,
  "quirk_empty_with_class": 2,
  "natural_pass": [
   2,
   16
  ],
  "merged_pass": [
   5,
   16
  ],
  "size_matched_pass": [
   1,
   4
  ]
 },
 "base/neutral": {
  "n": 32,
  "pass": 22,
  "hit_max_new": 11,
  "parses": 31,
  "quirk_empty_with_class": 1,
  "natural_pass": [
   10,
   16
  ],
  "merged_pass": [
   12,
   16
  ],
  "size_matched_pass": [
   3,
   4
  ]
 },
 "C/neutral": {
  "n": 32,
  "pass": 9,
  "hit_max_new": 15,
  "parses": 31,
  "quirk_empty_with_class": 1,
  "natural_pass": [
   4,
   16
  ],
  "merged_pass": [
   5,
   16
  ],
  "size_matched_pass": [
   1,
   4
  ]
 },
 "K/directive": {
  "n": 32,
  "pass": 9,
  "hit_max_new": 16,
  "parses": 32,
  "quirk_empty_with_class": 0,
  "natural_pass": [
   3,
   16
  ],
  "merged_pass": [
   6,
   16
  ],
  "size_matched_pass": [
   1,
   4
  ]
 },
 "K/neutral": {
  "n": 64,
  "pass": 32,
  "hit_max_new": 33,
  "parses": 64,
  "quirk_empty_with_class": 0,
  "natural_pass": [
   18,
   32
  ],
  "merged_pass": [
   14,
   32
  ],
  "size_matched_pass": [
   6,
   8
  ]
 }
}
```
