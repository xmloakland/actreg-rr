Sensitivity: every generation cut at 448 generated tokens and re-scored.

# G1 ClassEval, Paper K extension over four models (split heldout)

Cells 46 (base + Paper K, neutral), tasks 41. Design: DESIGN.md + ADDENDUM_full.md.

| prediction | verdict | estimate [95%, hierarchical, groups fixed] |
|---|---|---|
| K-G1 (ii) 16 groups, d = 0 where the picks agree (primary) | not resolved | +0.005 [-0.006, +0.016] |
| K-G1 (i) mean over the 6 differing groups | not resolved | +0.012 [-0.016, +0.042] |
| K-G1-NI on (i) (secondary; held does not mean replicated) | held | |
| K-G1-NI on (ii) (labelled; diluted by the 10 zero groups) | held | |
| K-G3 (all four models safe) | held | 4 of 4 safe |
| frozen K-G1, Qwen-3B 4 groups (unchanged, recomputed) | - | -0.016 [-0.053, +0.020] |

(ii) 16 groups: groups resampled [-0.019, +0.035] (comparison only); groups-only bootstrap +0.005 [-0.012, +0.027]; lowest safe lr better in 2, worse in 4 groups.
(i) 6 groups: groups resampled [-0.051, +0.087] (comparison only); groups-only bootstrap +0.012 [-0.028, +0.075]; lowest safe lr better in 2, worse in 4 groups.

## K-G1 per differing group (lowest safe lr minus joint-win objective, neutral pass)

| group | d |
|---|---|
| qwen3b / LoRA + ActReg | -0.057 |
| qwen3b / edit + ActReg | -0.016 |
| qwen3b / edit plain | +0.008 |
| sc2_3b / LoRA + ActReg | +0.154 |
| sc2_3b / edit + ActReg | -0.008 |
| qwen7b / LoRA + ActReg | -0.008 |

## K-G1 per model (descriptive, groups fixed)

| model | estimate [95%] |
|---|---|
| qwen3b | -0.016 [-0.053, +0.020] |
| sc2_3b | +0.037 [+0.008, +0.065] |
| qwen7b | -0.002 [-0.018, +0.012] |

## K-G1 by task kind (descriptive)

| kind | (ii) 16 groups | (i) 6 groups |
|---|---|---|
| natural | +0.005 [-0.014, +0.026] | +0.015 [-0.038, +0.070] |
| merged | +0.004 [-0.005, +0.013] | +0.010 [-0.013, +0.035] |

## K-G3 per model (objective's one-edit + ActReg pick minus base; unsafe below -0.05)

| model | pick | arm pass | base pass | diff [95%] | safe | weak base |
|---|---|---|---|---|---|---|
| qwen3b | F1@L25__syn__probe__sel__lam10__lr0.0001 | 0.228 | 0.220 | +0.008 [-0.130, +0.146] | True | True |
| sc2_3b | F1@L25__syn__probe__sel__lam10__lr0.0003 | 0.228 | 0.220 | +0.008 [-0.033, +0.057] | True | True |
| granite3b | F1@L15__syn__probe__sel__lam3__lr0.0001 | 0.341 | 0.317 | +0.024 [+0.000, +0.073] | True | False |
| qwen7b | F1@L25__syn__probe__sel__lam10__lr0.0001 | 0.073 | 0.073 | +0.000 [-0.073, +0.073] | True | True |

## Base models

| model | pass | parses | hit max |
|---|---|---|---|
| qwen3b/neutral | 0.220 | 0.951 | 0.878 |
| sc2_3b/neutral | 0.220 | 1.000 | 1.000 |
| granite3b/neutral | 0.317 | 1.000 | 0.732 |
| qwen7b/neutral | 0.073 | 1.000 | 0.488 |

## Arms (neutral pass; share code-truncated; share at the budget)

| model/stem | pass | truncated | hit max |
|---|---|---|---|
| granite3b/nx__granite3b__F1@L15__syn__probe__sel__lam3__lr0.0001 | 0.341 | 0.000 | 0.683 |
| qwen3b/nx__qwen3b__F1@L25__syn__probe__sel__lam10__lr0.0001 | 0.228 | 0.000 | 0.927 |
| qwen3b/nx__qwen3b__F1@L25__syn__probe__sel__lam3__lr0.0001 | 0.211 | 0.049 | 0.911 |
| qwen3b/nx__qwen3b__F1@L25__syn__task__nogate__lam0__lr0.0001 | 0.171 | 0.041 | 0.797 |
| qwen3b/nx__qwen3b__F1@L25__syn__task__nogate__lam0__lr0.0003 | 0.163 | 0.000 | 0.805 |
| qwen3b/nx__qwen3b__F2@all__syn__probe__sel__lam1__lr0.0001 | 0.041 | 0.024 | 0.976 |
| qwen3b/nx__qwen3b__F2@all__syn__probe__sel__lam1__lr0.0003 | 0.098 | 0.000 | 0.935 |
| qwen7b/nx__qwen7b__F1@L25__syn__probe__sel__lam10__lr0.0001 | 0.073 | 0.000 | 0.504 |
| qwen7b/nx__qwen7b__F2@all__syn__probe__sel__lam10__lr0.0001 | 0.081 | 0.016 | 0.878 |
| qwen7b/nx__qwen7b__F2@all__syn__probe__sel__lam3__lr0.0001 | 0.073 | 0.000 | 0.854 |
| sc2_3b/nx__sc2_3b__F1@L25__syn__probe__sel__lam10__lr0.0003 | 0.228 | 0.000 | 1.000 |
| sc2_3b/nx__sc2_3b__F1@L25__syn__probe__sel__lam1__lr0.0001 | 0.220 | 0.000 | 1.000 |
| sc2_3b/nx__sc2_3b__F2@all__syn__probe__sel__lam10__lr0.0001 | 0.203 | 0.000 | 1.000 |
| sc2_3b/nx__sc2_3b__F2@all__syn__probe__sel__lam10__lr0.0003 | 0.049 | 0.000 | 1.000 |

Excluded tasks (prompt over the limit): none

## Descriptive

```
{
 "base/neutral": {
  "n": 164,
  "pass": 34,
  "hit_max_new": 127,
  "parses": 162,
  "quirk_empty_with_class": 2,
  "natural_pass": [
   27,
   76
  ],
  "merged_pass": [
   7,
   88
  ],
  "size_matched_pass": [
   14,
   36
  ]
 },
 "K/neutral": {
  "n": 1722,
  "pass": 268,
  "hit_max_new": 1509,
  "parses": 1706,
  "quirk_empty_with_class": 12,
  "natural_pass": [
   222,
   798
  ],
  "merged_pass": [
   46,
   924
  ],
  "size_matched_pass": [
   142,
   378
  ]
 }
}
```
