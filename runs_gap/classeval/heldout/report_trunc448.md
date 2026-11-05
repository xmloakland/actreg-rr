Sensitivity: every generation cut at 448 generated tokens and re-scored.

# G1 ClassEval confirmatory report (split heldout)

Cells 31, tasks 41. Design: runs_gap/classeval/DESIGN.md.

| prediction | verdict | estimate [95%] |
|---|---|---|
| K-G1-NI (secondary; held does not mean replicated) | not resolved | |
| K-G1 | not resolved | -0.016 [-0.053, +0.020] |
| K-G4 | out of scope (trimmed design, DESIGN.md) | - |
| K-G2 | out of scope (trimmed design, DESIGN.md) |  |
| K-G3 | held | qwen3b +0.008 |
| C-G1 | not resolved | +0.122 [-0.008, +0.248], sign-flip p 0.125 |
| C-G1b | out of scope (trimmed design, DESIGN.md) | |
| C-G2 | not resolved (no original-order collapse where defined) | |
| C-G3 | not resolved (too few entry NameErrors) | |

Floor: {"models_below": [], "pooled_k_directive_pass": null, "floor": false}

## Base models

| model/prompt | pass | joint | parses | hit max |
|---|---|---|---|---|
| qwen3b/neutral | 0.220 | 0.000 | 0.951 | 0.878 |

## Paper K, per criterion (neutral pass; unsafe = below base - 0.05)

| rule | groups | mean | unsafe |
|---|---|---|---|
| R-loss | 1 | +0.098 | 1 |
| R-lowlr | 3 | +0.141 | 1 |
| R-lowlr-safe | 3 | +0.141 | 1 |
| R-proposed | 3 | +0.163 | 2 |
| R-rewrite | 3 | +0.163 | 2 |
| R-safety | 2 | +0.106 | 1 |
| R-usefulness | 2 | +0.163 | 1 |

## Paper C, per model (neutral)

| model | orig | facade | collapsed o/f | entry-NE diff |
|---|---|---|---|---|
| qwen3b | 0.138 | 0.260 | 6/4 | +0.000 |

## Descriptive

```
{
 "base/neutral": {
  "n": 41,
  "pass": 9,
  "hit_max_new": 36,
  "parses": 39,
  "quirk_empty_with_class": 2,
  "natural_pass": [
   6,
   19
  ],
  "merged_pass": [
   3,
   22
  ],
  "size_matched_pass": [
   2,
   9
  ]
 },
 "C/neutral": {
  "n": 492,
  "pass": 98,
  "hit_max_new": 390,
  "parses": 485,
  "quirk_empty_with_class": 7,
  "natural_pass": [
   73,
   228
  ],
  "merged_pass": [
   25,
   264
  ],
  "size_matched_pass": [
   42,
   108
  ]
 },
 "K/neutral": {
  "n": 738,
  "pass": 112,
  "hit_max_new": 658,
  "parses": 724,
  "quirk_empty_with_class": 11,
  "natural_pass": [
   88,
   342
  ],
  "merged_pass": [
   24,
   396
  ],
  "size_matched_pass": [
   57,
   162
  ]
 }
}
```
