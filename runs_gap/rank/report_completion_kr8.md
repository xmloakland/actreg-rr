# G3 rank study: report

Gate: {'passed': False, 'r8_passed': True, 'base_passed': False}. Order check: True.

| prediction | combined verdict | per contrast |
|---|---|---|
| R2 | not resolved | {"qwen3b": {"qwen3b.r4": "held", "qwen3b.r8": "not resolved", "qwen3b.r16": "not resolved", "qwen3b.r32": "not resolved", "qwen3b.r32a32": "not resolved"}, "sc2_3b": {"sc2_3b.r4": "not held", "sc2_3b.r8": "not resolved", "sc2_3b.r16": "not held", "sc2_3b.r32": "not held"}} |
| R3 | not resolved | {"qwen3b": {"r4": "held", "r16": "not resolved", "r32": "not resolved"}, "sc2_3b": {"r4": "not resolved", "r16": "not resolved", "r32": "not resolved"}} |
| R4 | not resolved | {"qwen3b": {"r4": "not resolved", "r16": "not resolved", "r32": "not resolved"}, "sc2_3b": {"r4": "not resolved", "r16": "held", "r32": "not resolved"}} |
| R5 | held | "" |

| cell | seeds | scale | T neutral pass | T directive joint | edit norm |
|---|---|---|---|---|---|
| qwen3b.r4.lr0.0001 | [700, 701, 702] | 2 | 0.870 | 0.472 | 3.64 |
| qwen3b.r8.lr0.0001 | [700, 701, 702] | 2 | 0.731 | 0.556 | 4.252 |
| qwen3b.r16.lr0.0001 | [700, 701, 702] | 2 | 0.546 | 0.509 | 4.901 |
| qwen3b.r32.lr0.0001 | [700, 701, 702] | 2 | 0.509 | 0.417 | 6.532 |
| qwen3b.r32a32.lr0.0001 | [700, 701, 702] | 1 | 0.648 | 0.537 | 3.476 |
| sc2_3b.r4.lr0.0003 | [700, 701, 702] | 2 | 0.481 | 0.509 | 5.86 |
| sc2_3b.r8.lr0.0003 | [700, 701, 702] | 2 | 0.454 | 0.481 | 7.303 |
| sc2_3b.r16.lr0.0003 | [700, 701, 702] | 2 | 0.481 | 0.481 | 9.337 |
| sc2_3b.r32.lr0.0003 | [700, 701, 702] | 2 | 0.194 | 0.204 | 25.5 |
| qwen3b.r4.lr0.0003 | [700, 701] | 2 | 0.569 | 0.583 | 6.98 |
| qwen3b.r8.lr0.0003 | [700, 701] | 2 | 0.569 | 0.458 | 9.368 |
| qwen3b.r32.lr0.0003 | [700, 701] | 2 | 0.514 | 0.500 | 21.48 |

R1 (descriptive): a 3x rate step vs an 8x rank step under alpha = 2r.
Exploratory: the +-0.05 lines, the neighbour contrasts, the directive sensitivity and the secondary outcomes. sc2_3b's R3/R4 are read in an already-unsafe regime. Intervals are in the JSON.
