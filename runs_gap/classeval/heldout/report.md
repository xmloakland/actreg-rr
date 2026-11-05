# G1 ClassEval confirmatory report (split heldout)

Cells 31, tasks 41. Design: runs_gap/classeval/DESIGN.md.

| prediction | verdict | estimate [95%] |
|---|---|---|
| K-G1-NI (secondary; held does not mean replicated) | not resolved | |
| K-G1 | not resolved | +0.012 [-0.057, +0.083] |
| K-G4 | out of scope (trimmed design, DESIGN.md) | - |
| K-G2 | out of scope (trimmed design, DESIGN.md) |  |
| K-G3 | held | qwen3b +0.065 |
| C-G1 | not resolved | +0.285 [+0.065, +0.480], sign-flip p 0.0625 |
| C-G1b | out of scope (trimmed design, DESIGN.md) | |
| C-G2 | held | |
| C-G3 | not resolved (too few entry NameErrors) | |

Floor: {"models_below": [], "pooled_k_directive_pass": null, "floor": false}

## Base models

| model/prompt | pass | joint | parses | hit max |
|---|---|---|---|---|
| qwen3b/neutral | 0.463 | 0.000 | 0.854 | 0.683 |

## Paper K, per criterion (neutral pass; unsafe = below base - 0.05)

| rule | groups | mean | unsafe |
|---|---|---|---|
| R-loss | 1 | +0.220 | 1 |
| R-lowlr | 3 | +0.404 | 1 |
| R-lowlr-safe | 3 | +0.404 | 1 |
| R-proposed | 3 | +0.388 | 1 |
| R-rewrite | 3 | +0.388 | 1 |
| R-safety | 2 | +0.366 | 1 |
| R-usefulness | 2 | +0.374 | 1 |

## Paper C, per model (neutral)

| model | orig | facade | collapsed o/f | entry-NE diff |
|---|---|---|---|---|
| qwen3b | 0.264 | 0.549 | 3/0 | -0.012 |

## Descriptive

```
{
 "base/neutral": {
  "n": 41,
  "pass": 19,
  "hit_max_new": 28,
  "parses": 35,
  "quirk_empty_with_class": 6,
  "natural_pass": [
   5,
   19
  ],
  "merged_pass": [
   14,
   22
  ],
  "size_matched_pass": [
   1,
   9
  ]
 },
 "C/neutral": {
  "n": 492,
  "pass": 200,
  "hit_max_new": 166,
  "parses": 473,
  "quirk_empty_with_class": 19,
  "natural_pass": [
   92,
   228
  ],
  "merged_pass": [
   108,
   264
  ],
  "size_matched_pass": [
   43,
   108
  ]
 },
 "K/neutral": {
  "n": 738,
  "pass": 292,
  "hit_max_new": 329,
  "parses": 719,
  "quirk_empty_with_class": 16,
  "natural_pass": [
   157,
   342
  ],
  "merged_pass": [
   135,
   396
  ],
  "size_matched_pass": [
   64,
   162
  ]
 }
}
```
