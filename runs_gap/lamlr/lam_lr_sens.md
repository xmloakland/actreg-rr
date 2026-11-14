# Learning rate against regularization strength (replication selection grid, V, post hoc)

| model | approach | pass: range lr | range lambda | eta2 lr | eta2 lambda | joint: range lr | range lambda | eta2 lr | eta2 lambda | safe by lr (1e-4,3e-4,1e-3) | safe by lambda (1,3,10) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen3b | edit, regularized | 0.170 | 0.126 | 0.49 | 0.24 | 0.211 | 0.141 | 0.56 | 0.16 | [3, 3, 3] | [3, 3, 3] |
| qwen3b | LoRA, regularized | 0.685 | 0.241 | 0.88 | 0.12 | 0.670 | 0.200 | 0.88 | 0.07 | [3, 2, 0] | [2, 2, 1] |
| sc2_3b | edit, regularized | 0.367 | 0.241 | 0.61 | 0.20 | 0.141 | 0.085 | 0.51 | 0.07 | [3, 2, 0] | [1, 2, 2] |
| sc2_3b | edit x3, regularized | 0.278 | 0.107 | 0.82 | 0.04 | 0.159 | 0.178 | 0.37 | 0.44 | [2, 0, 0] | [0, 1, 1] |
| sc2_3b | LoRA, regularized | 0.470 | 0.248 | 0.79 | 0.18 | 0.622 | 0.159 | 0.92 | 0.04 | [1, 1, 0] | [0, 0, 2] |
| granite3b | edit, regularized | 0.467 | 0.181 | 0.68 | 0.10 | 0.144 | 0.093 | 0.64 | 0.10 | [3, 1, 0] | [1, 1, 2] |
| granite3b | edit x3, regularized | 0.344 | 0.159 | 0.74 | 0.17 | 0.267 | 0.178 | 0.46 | 0.11 | [2, 0, 0] | [0, 1, 1] |
| granite3b | LoRA, regularized | 0.422 | 0.400 | 0.29 | 0.19 | 0.289 | 0.348 | 0.18 | 0.15 | [0, 0, 0] | [0, 0, 0] |
| qwen7b | edit, regularized | 0.093 | 0.074 | 0.26 | 0.18 | 0.152 | 0.104 | 0.55 | 0.29 | [1, 0, 0] | [0, 0, 1] |
| qwen7b | edit x3, regularized | 0.189 | 0.170 | 0.45 | 0.24 | 0.204 | 0.100 | 0.73 | 0.04 | [3, 3, 3] | [3, 3, 3] |
| qwen7b | LoRA, regularized | 0.489 | 0.267 | 0.71 | 0.04 | 0.531 | 0.139 | 0.91 | 0.05 | [3, 3, 2] | [2, 3, 3] |
