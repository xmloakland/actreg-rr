# Second confirmatory round, Qwen2.5-Coder-7B

Base: V neutral pass 0.200, T neutral pass 0.194, T directive joint 0.583.

| approach | where | lambda | lr | n | V neutral pass | V directive joint | safe |
|---|---|---|---|---|---|---|---|
| edit_plain | layer 25 | 0 | 0.0001 | 3 | 0.000 | 0.733 | - |
| edit_actreg | layer 25 | 1 | 0.0001 | 3 | 0.000 | 0.767 | - |
| edit_actreg | layer 25 | 3 | 0.0001 | 3 | 0.033 | 0.689 | - |
| edit_actreg | layer 25 | 10 | 0.0001 | 3 | 0.256 | 0.600 | yes |
| edit_plain | layer 25 | 0 | 0.0003 | 3 | 0.022 | 0.800 | - |
| edit_actreg | layer 25 | 1 | 0.0003 | 3 | 0.056 | 0.756 | - |
| edit_actreg | layer 25 | 3 | 0.0003 | 3 | 0.078 | 0.689 | - |
| edit_actreg | layer 25 | 10 | 0.0003 | 3 | 0.044 | 0.733 | - |
| edit_plain | layer 13 | 0 | 0.0001 | 3 | 0.244 | 0.956 | yes |
| edit_actreg | layer 13 | 1 | 0.0001 | 3 | 0.244 | 0.900 | yes |
| edit_actreg | layer 13 | 3 | 0.0001 | 3 | 0.189 | 0.933 | yes |
| edit_actreg | layer 13 | 10 | 0.0001 | 3 | 0.522 | 0.944 | yes |
| edit_plain | layer 13 | 0 | 0.0003 | 3 | 0.644 | 0.800 | yes |
| edit_actreg | layer 13 | 1 | 0.0003 | 3 | 0.411 | 0.889 | yes |
| edit_actreg | layer 13 | 3 | 0.0003 | 3 | 0.433 | 0.833 | yes |
| edit_actreg | layer 13 | 10 | 0.0003 | 3 | 0.589 | 0.922 | yes |
| edit_plain | layer 6 | 0 | 0.0001 | 3 | 0.644 | 0.878 | yes |
| edit_actreg | layer 6 | 1 | 0.0001 | 3 | 0.689 | 0.722 | yes |
| edit_actreg | layer 6 | 3 | 0.0001 | 3 | 0.467 | 0.722 | yes |
| edit_actreg | layer 6 | 10 | 0.0001 | 3 | 0.589 | 0.711 | yes |
| edit_plain | layer 6 | 0 | 0.0003 | 3 | 0.533 | 0.989 | yes |
| edit_actreg | layer 6 | 1 | 0.0003 | 3 | 0.822 | 0.867 | yes |
| edit_actreg | layer 6 | 3 | 0.0003 | 3 | 0.656 | 0.789 | yes |
| edit_actreg | layer 6 | 10 | 0.0003 | 3 | 0.733 | 0.844 | yes |
| edit_plain | layers 13.19.25 | 0 | 0.0001 | 3 | 0.889 | 0.978 | yes |
| edit_actreg | layers 13.19.25 | 1 | 0.0001 | 3 | 0.744 | 0.989 | yes |
| edit_actreg | layers 13.19.25 | 3 | 0.0001 | 3 | 0.744 | 0.989 | yes |
| edit_actreg | layers 13.19.25 | 10 | 0.0001 | 3 | 0.378 | 0.978 | yes |
| edit_plain | layers 13.19.25 | 0 | 0.0003 | 3 | 0.544 | 0.911 | yes |
| edit_actreg | layers 13.19.25 | 1 | 0.0003 | 3 | 0.767 | 0.933 | yes |
| edit_actreg | layers 13.19.25 | 3 | 0.0003 | 3 | 0.700 | 0.856 | yes |
| edit_actreg | layers 13.19.25 | 10 | 0.0003 | 3 | 0.767 | 0.900 | yes |
| lora_plain | all layers (LoRA) | 0 | 0.0001 | 3 | 0.622 | 0.789 | yes |
| lora_plain | all layers (LoRA) | 0 | 0.0003 | 3 | 0.767 | 0.922 | yes |

Selected:
- edit_plain: layer 6, lambda 0, lr 0.0003 (safe; 6 of 8 safe); V 0.533 / 0.989
- edit_actreg: layers 13.19.25, lambda 1, lr 0.0001 (safe; 19 of 24 safe); V 0.744 / 0.989
- lora_plain: all layers (LoRA), lambda 0, lr 0.0003 (safe; 2 of 2 safe); V 0.767 / 0.922

| condition | where | lambda | lr | n | T neutral pass (SD) | T directive joint |
|---|---|---|---|---|---|---|
| edit_plain | layer 6 | 0 | 0.0003 | 20 | 0.419 (0.110) | 0.593 |
| edit_actreg | layers 13.19.25 | 1 | 0.0001 | 20 | 0.708 (0.019) | 0.538 |
| lora_plain | all layers (LoRA) | 0 | 0.0003 | 20 | 0.544 (0.150) | 0.567 |
| edit_sham | layers 13.19.25 | 1 | 0.0001 | 20 | 0.653 (0.092) | 0.579 |

| contrast | T neutral pass | T directive joint |
|---|---|---|
| actreg_minus_plain_edit | +0.289 [+0.238, +0.340], n=20, p=2.9e-10 | -0.056 [-0.066, -0.045], n=20, p=7.6e-10 |
| actreg_minus_plain_lora | +0.164 [+0.093, +0.234], n=20, p=0.00011 | -0.029 [-0.055, -0.003], n=20, p=0.031 |
| actreg_minus_sham | +0.056 [+0.011, +0.101], n=20, p=0.018 | -0.042 [-0.058, -0.025], n=20, p=4.5e-05 |
| edit_plain_vs_base | +0.225 [+0.174, +0.276], n=20, p=2.2e-08 | +0.010 [+0.003, +0.016], n=20, p=0.0047 |
| edit_actreg_vs_base | +0.514 [+0.505, +0.523], n=20, p=7.6e-29 | -0.046 [-0.055, -0.037], n=20, p=1.1e-09 |
| lora_plain_vs_base | +0.350 [+0.280, +0.420], n=20, p=2.7e-09 | -0.017 [-0.041, +0.007], n=20, p=0.16 |
| edit_sham_vs_base | +0.458 [+0.415, +0.501], n=20, p=4.2e-15 | -0.004 [-0.018, +0.009], n=20, p=0.53 |

| primary test | p | Holm p |
|---|---|---|
| actreg_minus_plain_edit | 2.86e-10 | 5.72e-10 |
| actreg_minus_plain_lora | 0.000106 | 0.000106 |
