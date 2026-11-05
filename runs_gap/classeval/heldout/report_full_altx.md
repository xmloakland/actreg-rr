Sensitivity: corrected extractor (gap_extract_audit.alt_extract).

# G1 ClassEval, Paper K extension over four models (split heldout)

Cells 46 (base + Paper K, neutral), tasks 41. Design: DESIGN.md + ADDENDUM_full.md.

| prediction | verdict | estimate [95%, hierarchical, groups fixed] |
|---|---|---|
| K-G1 (ii) 16 groups, d = 0 where the picks agree (primary) | not resolved | +0.022 [-0.002, +0.048] |
| K-G1 (i) mean over the 6 differing groups | not resolved | +0.060 [-0.005, +0.127] |
| K-G1-NI on (i) (secondary; held does not mean replicated) | held | |
| K-G1-NI on (ii) (labelled; diluted by the 10 zero groups) | held | |
| K-G3 (all four models safe) | not held | 3 of 4 safe |
| frozen K-G1, Qwen-3B 4 groups (unchanged, recomputed) | - | +0.012 [-0.057, +0.083] |

(ii) 16 groups: groups resampled [-0.024, +0.090] (comparison only); groups-only bootstrap +0.022 [-0.011, +0.075]; lowest safe lr better in 3, worse in 3 groups.
(i) 6 groups: groups resampled [-0.066, +0.226] (comparison only); groups-only bootstrap +0.060 [-0.031, +0.195]; lowest safe lr better in 3, worse in 3 groups.

## K-G1 per differing group (lowest safe lr minus joint-win objective, neutral pass)

| group | d |
|---|---|
| qwen3b / LoRA + ActReg | +0.024 |
| qwen3b / edit + ActReg | -0.049 |
| qwen3b / edit plain | +0.073 |
| sc2_3b / LoRA + ActReg | +0.374 |
| sc2_3b / edit + ActReg | -0.008 |
| qwen7b / LoRA + ActReg | -0.057 |

## K-G1 per model (descriptive, groups fixed)

| model | estimate [95%] |
|---|---|
| qwen3b | +0.012 [-0.057, +0.083] |
| sc2_3b | +0.091 [+0.030, +0.152] |
| qwen7b | -0.014 [-0.047, +0.020] |

## K-G1 by task kind (descriptive)

| kind | (ii) 16 groups | (i) 6 groups |
|---|---|---|
| natural | +0.024 [-0.007, +0.056] | +0.064 [-0.018, +0.149] |
| merged | +0.021 [-0.009, +0.051] | +0.056 [-0.023, +0.136] |

## K-G3 per model (objective's one-edit + ActReg pick minus base; unsafe below -0.05)

| model | pick | arm pass | base pass | diff [95%] | safe | weak base |
|---|---|---|---|---|---|---|
| qwen3b | F1@L25__syn__probe__sel__lam10__lr0.0001 | 0.528 | 0.585 | -0.057 [-0.244, +0.130] | False | False |
| sc2_3b | F1@L25__syn__probe__sel__lam10__lr0.0003 | 0.675 | 0.659 | +0.016 [-0.073, +0.114] | True | False |
| granite3b | F1@L15__syn__probe__sel__lam3__lr0.0001 | 0.878 | 0.854 | +0.024 [+0.000, +0.073] | True | False |
| qwen7b | F1@L25__syn__probe__sel__lam10__lr0.0001 | 0.098 | 0.098 | +0.000 [-0.073, +0.073] | True | True |

## Base models

| model | pass | parses | hit max |
|---|---|---|---|
| qwen3b/neutral | 0.585 | 1.000 | 0.683 |
| sc2_3b/neutral | 0.659 | 1.000 | 1.000 |
| granite3b/neutral | 0.854 | 1.000 | 0.024 |
| qwen7b/neutral | 0.098 | 1.000 | 0.000 |

## Arms (neutral pass; share code-truncated; share at the budget)

| model/stem | pass | truncated | hit max |
|---|---|---|---|
| granite3b/nx__granite3b__F1@L15__syn__probe__sel__lam3__lr0.0001 | 0.878 | 0.000 | 0.057 |
| qwen3b/nx__qwen3b__F1@L25__syn__probe__sel__lam10__lr0.0001 | 0.528 | 0.000 | 0.634 |
| qwen3b/nx__qwen3b__F1@L25__syn__probe__sel__lam3__lr0.0001 | 0.480 | 0.000 | 0.447 |
| qwen3b/nx__qwen3b__F1@L25__syn__task__nogate__lam0__lr0.0001 | 0.488 | 0.000 | 0.366 |
| qwen3b/nx__qwen3b__F1@L25__syn__task__nogate__lam0__lr0.0003 | 0.415 | 0.000 | 0.309 |
| qwen3b/nx__qwen3b__F2@all__syn__probe__sel__lam1__lr0.0001 | 0.244 | 0.024 | 0.520 |
| qwen3b/nx__qwen3b__F2@all__syn__probe__sel__lam1__lr0.0003 | 0.220 | 0.000 | 0.398 |
| qwen7b/nx__qwen7b__F1@L25__syn__probe__sel__lam10__lr0.0001 | 0.098 | 0.000 | 0.000 |
| qwen7b/nx__qwen7b__F2@all__syn__probe__sel__lam10__lr0.0001 | 0.244 | 0.008 | 0.195 |
| qwen7b/nx__qwen7b__F2@all__syn__probe__sel__lam3__lr0.0001 | 0.187 | 0.000 | 0.171 |
| sc2_3b/nx__sc2_3b__F1@L25__syn__probe__sel__lam10__lr0.0003 | 0.675 | 0.000 | 1.000 |
| sc2_3b/nx__sc2_3b__F1@L25__syn__probe__sel__lam1__lr0.0001 | 0.667 | 0.000 | 1.000 |
| sc2_3b/nx__sc2_3b__F2@all__syn__probe__sel__lam10__lr0.0001 | 0.488 | 0.000 | 1.000 |
| sc2_3b/nx__sc2_3b__F2@all__syn__probe__sel__lam10__lr0.0003 | 0.114 | 0.000 | 1.000 |

Excluded tasks (prompt over the limit): none

## Descriptive

```
{
 "base/neutral": {
  "n": 164,
  "pass": 90,
  "hit_max_new": 70,
  "parses": 164,
  "quirk_empty_with_class": 0,
  "natural_pass": [
   35,
   76
  ],
  "merged_pass": [
   55,
   88
  ],
  "size_matched_pass": [
   15,
   36
  ]
 },
 "K/neutral": {
  "n": 1722,
  "pass": 704,
  "hit_max_new": 873,
  "parses": 1718,
  "quirk_empty_with_class": 0,
  "natural_pass": [
   367,
   798
  ],
  "merged_pass": [
   337,
   924
  ],
  "size_matched_pass": [
   161,
   378
  ]
 }
}
```
