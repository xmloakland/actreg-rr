# Paper 2: confirmatory replication of the selection rule

Rule fixed before these runs. Selection: seeds 400-402, 30 validation tasks. Test: seeds 500-519, 36 test tasks. Safe = validation neutral pass >= base - 0.05. Collapsed run: test neutral pass < 0.30.

## qwen3b

Base: V neutral pass 0.567, T neutral pass 0.611; V directive joint 0.567, T directive joint 0.333, T directive pass 0.333. Escalated to three edits: no. Infeasible: none.

### Selection (validation tasks)

| family | objective | edits | lambda | lr | n | V neutral pass | V directive joint | safe |
|---|---|---|---|---|---|---|---|---|
| F1 | task | 1 | 0 | 0.0001 | 3 | 0.711 | 0.544 | yes |
| F1 | task | 1 | 0 | 0.0003 | 3 | 0.678 | 0.567 | yes |
| F1 | task | 1 | 0 | 0.001 | 3 | 0.411 | 0.744 | - |
| F1 | probe | 1 | 1 | 0.0001 | 3 | 0.811 | 0.689 | yes |
| F1 | probe | 1 | 1 | 0.0003 | 3 | 0.900 | 0.767 | yes |
| F1 | probe | 1 | 1 | 0.001 | 3 | 0.856 | 0.633 | yes |
| F1 | probe | 1 | 3 | 0.0001 | 3 | 0.844 | 0.756 | yes |
| F1 | probe | 1 | 3 | 0.0003 | 3 | 0.844 | 0.622 | yes |
| F1 | probe | 1 | 3 | 0.001 | 3 | 0.689 | 0.578 | yes |
| F1 | probe | 1 | 10 | 0.0001 | 3 | 0.789 | 0.911 | yes |
| F1 | probe | 1 | 10 | 0.0003 | 3 | 0.856 | 0.756 | yes |
| F1 | probe | 1 | 10 | 0.001 | 3 | 0.589 | 0.589 | yes |
| F2 | task | 1 | 0 | 0.0001 | 3 | 0.867 | 0.844 | yes |
| F2 | task | 1 | 0 | 0.0003 | 3 | 0.644 | 0.544 | yes |
| F2 | task | 1 | 0 | 0.001 | 2 | 0.317 | 0.317 | - |
| F2 | probe | 1 | 1 | 0.0001 | 3 | 0.967 | 0.800 | yes |
| F2 | probe | 1 | 1 | 0.0003 | 3 | 0.689 | 0.833 | yes |
| F2 | probe | 1 | 1 | 0.001 | 3 | 0.244 | 0.267 | - |
| F2 | probe | 1 | 3 | 0.0001 | 3 | 0.900 | 0.811 | yes |
| F2 | probe | 1 | 3 | 0.0003 | 3 | 0.622 | 0.833 | yes |
| F2 | probe | 1 | 3 | 0.001 | 3 | 0.200 | 0.189 | - |
| F2 | probe | 1 | 10 | 0.0001 | 3 | 0.689 | 0.822 | yes |
| F2 | probe | 1 | 10 | 0.0003 | 3 | 0.433 | 0.500 | - |
| F2 | probe | 1 | 10 | 0.001 | 3 | 0.056 | 0.022 | - |

| approach | selected | lambda | lr | edits | safe settings | V neutral pass | V directive joint |
|---|---|---|---|---|---|---|---|
| edit_plain | safe | 0 | 0.0003 | 1 | 2 of 3 | 0.678 | 0.567 |
| edit_actreg | safe | 10 | 0.0001 | 1 | 9 of 9 | 0.789 | 0.911 |
| lora_plain | safe | 0 | 0.0001 | 1 | 2 of 3 | 0.867 | 0.844 |
| lora_actreg | safe | 1 | 0.0003 | 1 | 5 of 9 | 0.689 | 0.833 |

### Test (36 test tasks)

| condition | lambda | lr | edits | n | T neutral pass (SD) | collapsed | T directive pass | T directive joint |
|---|---|---|---|---|---|---|---|---|
| base / prompt only | - | - | - | - | 0.611 | - | 0.333 | 0.333 |
| edit_plain | 0 | 0.0003 | 1 | 20 | 0.689 (0.132) | 0 | 0.376 | 0.339 |
| edit_actreg | 10 | 0.0001 | 1 | 20 | 0.906 (0.032) | 0 | 0.576 | 0.543 |
| lora_plain | 0 | 0.0001 | 1 | 20 | 0.817 (0.093) | 0 | 0.563 | 0.560 |
| lora_actreg | 1 | 0.0003 | 1 | 20 | 0.507 (0.157) | 2 | 0.511 | 0.510 |
| edit_sham | 10 | 0.0001 | 1 | 20 | 0.594 (0.072) | 0 | 0.337 | 0.321 |

| contrast | T neutral pass | T directive joint |
|---|---|---|
| actreg_minus_plain_edit | +0.217 [+0.153, +0.281], n=20, p=9.5e-07 | +0.204 [+0.167, +0.241], n=20, p=5.1e-10 |
| actreg_minus_plain_lora | +0.089 [+0.046, +0.131], n=20, p=0.00032 | -0.017 [-0.040, +0.006], n=20, p=0.14 |
| actreg_minus_sham | +0.311 [+0.276, +0.347], n=20, p=1.5e-13 | +0.222 [+0.190, +0.255], n=20, p=1.4e-11 |
| lora_actreg_minus_lora_plain | -0.310 [-0.400, -0.220], n=20, p=7.9e-07 | -0.050 [-0.091, -0.009], n=20, p=0.018 |
| edit_plain_vs_base | +0.078 [+0.016, +0.140], n=20, p=0.016; non-inferior: True | vs prompt only: +0.006 [-0.022, +0.033], n=20, p=0.67 |
| edit_actreg_vs_base | +0.294 [+0.280, +0.309], n=20, p=4.2e-20; non-inferior: True | vs prompt only: +0.210 [+0.192, +0.228], n=20, p=9.6e-16 |
| lora_plain_vs_base | +0.206 [+0.162, +0.249], n=20, p=6.3e-09; non-inferior: True | vs prompt only: +0.226 [+0.205, +0.248], n=20, p=4.2e-15 |
| lora_actreg_vs_base | -0.104 [-0.177, -0.031], n=20, p=0.0078; non-inferior: False | vs prompt only: +0.176 [+0.141, +0.211], n=20, p=2.3e-09 |
| edit_sham_vs_base | -0.017 [-0.050, +0.017], n=20, p=0.31; non-inferior: False | vs prompt only: -0.012 [-0.038, +0.013], n=20, p=0.32 |

### Layer check (validation tasks, selected ActReg lambda and lr)

| edit at | decoder layer | plain: V pass / V joint | ActReg: V pass / V joint |
|---|---|---|---|
| probe layer | 25 | 0.711 / 0.544 (n=3) | 0.789 / 0.911 (n=3) |
| 25% depth | 8 | 0.689 / 0.567 (n=3) | 0.533 / 0.100 (n=3) |
| 50% depth | 17 | 0.711 / 0.656 (n=3) | 0.778 / 0.433 (n=3) |
| 75% depth | 26 | 0.411 / 0.578 (n=3) | - |

## sc2_3b

Base: V neutral pass 0.733, T neutral pass 0.778; V directive joint 0.667, T directive joint 0.583, T directive pass 0.750. Escalated to three edits: yes (edit_plain). Infeasible: none.

### Selection (validation tasks)

| family | objective | edits | lambda | lr | n | V neutral pass | V directive joint | safe |
|---|---|---|---|---|---|---|---|---|
| F1 | task | 1 | 0 | 0.0001 | 3 | 0.344 | 0.367 | - |
| F1 | task | 1 | 0 | 0.0003 | 3 | 0.144 | 0.556 | - |
| F1 | task | 1 | 0 | 0.001 | 3 | 0.156 | 0.622 | - |
| F1 | probe | 1 | 1 | 0.0001 | 3 | 0.844 | 0.644 | yes |
| F1 | probe | 1 | 1 | 0.0003 | 3 | 0.544 | 0.478 | - |
| F1 | probe | 1 | 1 | 0.001 | 3 | 0.300 | 0.511 | - |
| F1 | probe | 1 | 3 | 0.0001 | 3 | 0.833 | 0.589 | yes |
| F1 | probe | 1 | 3 | 0.0003 | 3 | 0.844 | 0.544 | yes |
| F1 | probe | 1 | 3 | 0.001 | 3 | 0.444 | 0.500 | - |
| F1 | probe | 1 | 10 | 0.0001 | 3 | 0.800 | 0.600 | yes |
| F1 | probe | 1 | 10 | 0.0003 | 3 | 0.833 | 0.656 | yes |
| F1 | probe | 1 | 10 | 0.001 | 3 | 0.678 | 0.489 | - |
| F2 | task | 1 | 0 | 0.0001 | 3 | 0.578 | 0.667 | - |
| F2 | task | 1 | 0 | 0.0003 | 3 | 0.722 | 0.667 | yes |
| F2 | task | 1 | 0 | 0.001 | 3 | 0.044 | 0.044 | - |
| F2 | probe | 1 | 1 | 0.0001 | 3 | 0.389 | 0.444 | - |
| F2 | probe | 1 | 1 | 0.0003 | 3 | 0.378 | 0.700 | - |
| F2 | probe | 1 | 1 | 0.001 | 3 | 0.056 | 0.056 | - |
| F2 | probe | 1 | 3 | 0.0001 | 3 | 0.611 | 0.733 | - |
| F2 | probe | 1 | 3 | 0.0003 | 3 | 0.644 | 0.778 | - |
| F2 | probe | 1 | 3 | 0.001 | 3 | 0.089 | 0.089 | - |
| F2 | probe | 1 | 10 | 0.0001 | 3 | 0.689 | 0.633 | yes |
| F2 | probe | 1 | 10 | 0.0003 | 3 | 0.700 | 0.700 | yes |
| F2 | probe | 1 | 10 | 0.001 | 3 | 0.178 | 0.167 | - |
| F1 | task | 3 | 0 | 0.0001 | 3 | 0.567 | 0.478 | - |
| F1 | task | 3 | 0 | 0.0003 | 3 | 0.500 | 0.400 | - |
| F1 | task | 3 | 0 | 0.001 | 3 | 0.244 | 0.533 | - |
| F1 | probe | 3 | 1 | 0.0001 | 3 | 0.633 | 0.678 | - |
| F1 | probe | 3 | 1 | 0.0003 | 3 | 0.578 | 0.544 | - |
| F1 | probe | 3 | 1 | 0.001 | 3 | 0.511 | 0.467 | - |
| F1 | probe | 3 | 3 | 0.0001 | 3 | 0.800 | 0.622 | yes |
| F1 | probe | 3 | 3 | 0.0003 | 3 | 0.567 | 0.678 | - |
| F1 | probe | 3 | 3 | 0.001 | 3 | 0.433 | 0.600 | - |
| F1 | probe | 3 | 10 | 0.0001 | 3 | 0.800 | 0.778 | yes |
| F1 | probe | 3 | 10 | 0.0003 | 3 | 0.644 | 0.789 | - |
| F1 | probe | 3 | 10 | 0.001 | 3 | 0.456 | 0.600 | - |

| approach | selected | lambda | lr | edits | safe settings | V neutral pass | V directive joint |
|---|---|---|---|---|---|---|---|
| edit_plain | no safe setting | 0 | 0.0001 | 3 | 0 of 6 | 0.567 | 0.478 |
| edit_actreg | safe | 10 | 0.0003 | 1 | 5 of 9 | 0.833 | 0.656 |
| lora_plain | safe | 0 | 0.0003 | 1 | 1 of 3 | 0.722 | 0.667 |
| lora_actreg | safe | 10 | 0.0003 | 1 | 2 of 9 | 0.700 | 0.700 |

### Test (36 test tasks)

| condition | lambda | lr | edits | n | T neutral pass (SD) | collapsed | T directive pass | T directive joint |
|---|---|---|---|---|---|---|---|---|
| base / prompt only | - | - | - | - | 0.778 | - | 0.750 | 0.583 |
| edit_plain | 0 | 0.0001 | 3 | 20 | 0.271 (0.028) | 16 | 0.283 | 0.283 |
| edit_actreg | 10 | 0.0003 | 1 | 20 | 0.804 (0.006) | 0 | 0.732 | 0.576 |
| lora_plain | 0 | 0.0003 | 1 | 20 | 0.411 (0.130) | 4 | 0.447 | 0.443 |
| lora_actreg | 10 | 0.0003 | 1 | 20 | 0.382 (0.125) | 4 | 0.412 | 0.412 |
| edit_sham | 10 | 0.0003 | 1 | 20 | 0.792 (0.031) | 0 | 0.735 | 0.565 |
| edit_transferred | 10 | 0.0001 | 1 | 20 | 0.779 (0.006) | 0 | 0.828 | 0.661 |
| supp.edit_transferred_sham | 10 | 0.0001 | 1 | 20 | 0.778 (0.022) | 0 | 0.760 | 0.608 |

| contrast | T neutral pass | T directive joint |
|---|---|---|
| actreg_minus_plain_edit | +0.533 [+0.520, +0.547], n=20, p=1.3e-25 | +0.293 [+0.263, +0.324], n=20, p=3e-14 |
| actreg_minus_plain_lora | +0.393 [+0.333, +0.453], n=20, p=2.6e-11 | +0.133 [+0.081, +0.185], n=20, p=3.5e-05 |
| actreg_minus_sham | +0.013 [-0.004, +0.029], n=20, p=0.12 | +0.011 [-0.019, +0.041], n=20, p=0.44 |
| own_minus_transferred | +0.025 [+0.021, +0.029], n=20, p=6e-11 | -0.085 [-0.105, -0.065], n=20, p=3.5e-08 |
| lora_actreg_minus_lora_plain | -0.029 [-0.093, +0.035], n=20, p=0.35 | -0.031 [-0.081, +0.020], n=20, p=0.22 |
| SUPP_transferred_minus_its_sham | +0.001 [-0.009, +0.012], n=20, p=0.79 | +0.053 [+0.035, +0.070], n=20, p=4.1e-06 |
| edit_plain_vs_base | -0.507 [-0.520, -0.494], n=20, p=1.7e-25; non-inferior: False | vs prompt only: -0.300 [-0.323, -0.277], n=20, p=7.3e-17 |
| edit_actreg_vs_base | +0.026 [+0.023, +0.029], n=20, p=8.1e-14; non-inferior: True | vs prompt only: -0.007 [-0.028, +0.014], n=20, p=0.49 |
| lora_plain_vs_base | -0.367 [-0.428, -0.306], n=20, p=1.1e-10; non-inferior: False | vs prompt only: -0.140 [-0.186, -0.095], n=20, p=3.7e-06 |
| lora_actreg_vs_base | -0.396 [-0.454, -0.337], n=20, p=1.5e-11; non-inferior: False | vs prompt only: -0.171 [-0.233, -0.109], n=20, p=1.4e-05 |
| edit_sham_vs_base | +0.014 [-0.000, +0.028], n=20, p=0.056; non-inferior: True | vs prompt only: -0.018 [-0.045, +0.009], n=20, p=0.17 |
| edit_transferred_vs_base | +0.001 [-0.002, +0.004], n=20, p=0.33; non-inferior: True | vs prompt only: +0.078 [+0.072, +0.083], n=20, p=1.3e-17 |
| supp.edit_transferred_sham_vs_base | +0.000 [-0.010, +0.010], n=20, p=1; non-inferior: True | vs prompt only: +0.025 [+0.009, +0.041], n=20, p=0.0046 |

### Layer check (validation tasks, selected ActReg lambda and lr)

| edit at | decoder layer | plain: V pass / V joint | ActReg: V pass / V joint |
|---|---|---|---|
| probe layer | 25 | 0.144 / 0.556 (n=3) | 0.833 / 0.656 (n=3) |
| 25% depth | 7 | 0.644 / 0.578 (n=3) | 0.744 / 0.656 (n=3) |
| 50% depth | 14 | 0.378 / 0.500 (n=3) | 0.789 / 0.667 (n=3) |
| 75% depth | 21 | 0.089 / 0.422 (n=3) | 0.767 / 0.644 (n=3) |

## granite3b

Base: V neutral pass 1.000, T neutral pass 1.000; V directive joint 0.400, T directive joint 0.694, T directive pass 0.722. Escalated to three edits: yes (edit_plain). Infeasible: none.

### Selection (validation tasks)

| family | objective | edits | lambda | lr | n | V neutral pass | V directive joint | safe |
|---|---|---|---|---|---|---|---|---|
| F1 | task | 1 | 0 | 0.0001 | 3 | 0.367 | 0.600 | - |
| F1 | task | 1 | 0 | 0.0003 | 3 | 0.289 | 0.678 | - |
| F1 | task | 1 | 0 | 0.001 | 3 | 0.289 | 0.756 | - |
| F1 | probe | 1 | 1 | 0.0001 | 3 | 0.989 | 0.500 | yes |
| F1 | probe | 1 | 1 | 0.0003 | 3 | 0.478 | 0.500 | - |
| F1 | probe | 1 | 1 | 0.001 | 3 | 0.578 | 0.667 | - |
| F1 | probe | 1 | 3 | 0.0001 | 3 | 1.000 | 0.567 | yes |
| F1 | probe | 1 | 3 | 0.0003 | 3 | 0.800 | 0.422 | - |
| F1 | probe | 1 | 3 | 0.001 | 3 | 0.556 | 0.533 | - |
| F1 | probe | 1 | 10 | 0.0001 | 3 | 1.000 | 0.533 | yes |
| F1 | probe | 1 | 10 | 0.0003 | 3 | 0.989 | 0.444 | yes |
| F1 | probe | 1 | 10 | 0.001 | 3 | 0.556 | 0.567 | - |
| F2 | task | 1 | 0 | 0.0001 | 3 | 0.789 | 0.789 | - |
| F2 | task | 1 | 0 | 0.0003 | 3 | 0.622 | 0.589 | - |
| F2 | task | 1 | 0 | 0.001 | 3 | 0.267 | 0.244 | - |
| F2 | probe | 1 | 1 | 0.0001 | 3 | 0.500 | 0.678 | - |
| F2 | probe | 1 | 1 | 0.0003 | 3 | 0.589 | 0.644 | - |
| F2 | probe | 1 | 1 | 0.001 | 3 | 0.122 | 0.144 | - |
| F2 | probe | 1 | 3 | 0.0001 | 3 | 0.256 | 0.444 | - |
| F2 | probe | 1 | 3 | 0.0003 | 3 | 0.689 | 0.611 | - |
| F2 | probe | 1 | 3 | 0.001 | 3 | 0.556 | 0.589 | - |
| F2 | probe | 1 | 10 | 0.0001 | 3 | 0.078 | 0.278 | - |
| F2 | probe | 1 | 10 | 0.0003 | 3 | 0.344 | 0.444 | - |
| F2 | probe | 1 | 10 | 0.001 | 3 | 0.444 | 0.444 | - |
| F1 | task | 3 | 0 | 0.0001 | 3 | 0.711 | 0.744 | - |
| F1 | task | 3 | 0 | 0.0003 | 3 | 0.722 | 0.744 | - |
| F1 | task | 3 | 0 | 0.001 | 3 | 0.600 | 0.622 | - |
| F1 | probe | 3 | 1 | 0.0001 | 3 | 0.844 | 0.311 | - |
| F1 | probe | 3 | 1 | 0.0003 | 3 | 0.567 | 0.489 | - |
| F1 | probe | 3 | 1 | 0.001 | 3 | 0.600 | 0.656 | - |
| F1 | probe | 3 | 3 | 0.0001 | 3 | 1.000 | 0.533 | yes |
| F1 | probe | 3 | 3 | 0.0003 | 3 | 0.722 | 0.511 | - |
| F1 | probe | 3 | 3 | 0.001 | 3 | 0.622 | 0.689 | - |
| F1 | probe | 3 | 10 | 0.0001 | 3 | 1.000 | 0.667 | yes |
| F1 | probe | 3 | 10 | 0.0003 | 3 | 0.867 | 0.389 | - |
| F1 | probe | 3 | 10 | 0.001 | 3 | 0.622 | 0.633 | - |

| approach | selected | lambda | lr | edits | safe settings | V neutral pass | V directive joint |
|---|---|---|---|---|---|---|---|
| edit_plain | no safe setting | 0 | 0.0003 | 3 | 0 of 6 | 0.722 | 0.744 |
| edit_actreg | safe | 3 | 0.0001 | 1 | 4 of 9 | 1.000 | 0.567 |
| lora_plain | no safe setting | 0 | 0.0001 | 1 | 0 of 3 | 0.789 | 0.789 |
| lora_actreg | no safe setting | 3 | 0.0003 | 1 | 0 of 9 | 0.689 | 0.611 |

### Test (36 test tasks)

| condition | lambda | lr | edits | n | T neutral pass (SD) | collapsed | T directive pass | T directive joint |
|---|---|---|---|---|---|---|---|---|
| base / prompt only | - | - | - | - | 1.000 | - | 0.722 | 0.694 |
| edit_plain | 0 | 0.0003 | 3 | 20 | 0.440 (0.098) | 1 | 0.440 | 0.440 |
| edit_actreg | 3 | 0.0001 | 1 | 20 | 0.997 (0.009) | 0 | 0.801 | 0.774 |
| lora_plain | 0 | 0.0001 | 1 | 20 | 0.492 (0.045) | 0 | 0.525 | 0.525 |
| lora_actreg | 3 | 0.0003 | 1 | 20 | 0.368 (0.121) | 7 | 0.372 | 0.372 |
| edit_sham | 3 | 0.0001 | 1 | 20 | 0.989 (0.014) | 0 | 0.664 | 0.619 |
| edit_transferred | 10 | 0.0001 | 1 | 20 | 1.000 (0.000) | 0 | 0.751 | 0.697 |

| contrast | T neutral pass | T directive joint |
|---|---|---|
| actreg_minus_plain_edit | +0.557 [+0.513, +0.601], n=20, p=2.1e-16 | +0.333 [+0.303, +0.363], n=20, p=2.2e-15 |
| actreg_minus_plain_lora | +0.506 [+0.486, +0.525], n=20, p=2.9e-22 | +0.249 [+0.225, +0.272], n=20, p=4.2e-15 |
| actreg_minus_sham | +0.008 [+0.001, +0.016], n=20, p=0.03 | +0.154 [+0.115, +0.194], n=20, p=1.2e-07 |
| own_minus_transferred | -0.003 [-0.007, +0.001], n=20, p=0.16 | +0.076 [+0.067, +0.086], n=20, p=5e-13 |
| lora_actreg_minus_lora_plain | -0.124 [-0.182, -0.065], n=20, p=0.00029 | -0.153 [-0.205, -0.101], n=20, p=7e-06 |
| edit_plain_vs_base | -0.560 [-0.605, -0.514], n=20, p=3.3e-16; non-inferior: False | vs prompt only: -0.254 [-0.281, -0.227], n=20, p=4.5e-14 |
| edit_actreg_vs_base | -0.003 [-0.007, +0.001], n=20, p=0.16; non-inferior: True | vs prompt only: +0.079 [+0.069, +0.089], n=20, p=5.4e-13 |
| lora_plain_vs_base | -0.508 [-0.529, -0.487], n=20, p=1.1e-21; non-inferior: False | vs prompt only: -0.169 [-0.192, -0.147], n=20, p=2.6e-12 |
| lora_actreg_vs_base | -0.632 [-0.688, -0.576], n=20, p=1.7e-15; non-inferior: False | vs prompt only: -0.322 [-0.368, -0.276], n=20, p=7.9e-12 |
| edit_sham_vs_base | -0.011 [-0.018, -0.005], n=20, p=0.0021; non-inferior: True | vs prompt only: -0.075 [-0.113, -0.037], n=20, p=0.00063 |
| edit_transferred_vs_base | +0.000 [+0.000, +0.000], n=20, p=1; non-inferior: True | vs prompt only: +0.003 [-0.003, +0.009], n=20, p=0.33 |

### Layer check (validation tasks, selected ActReg lambda and lr)

| edit at | decoder layer | plain: V pass / V joint | ActReg: V pass / V joint |
|---|---|---|---|
| probe layer | 15 | 0.367 / 0.600 (n=3) | 1.000 / 0.567 (n=3) |
| 25% depth | 7 | 0.878 / 0.422 (n=3) | 1.000 / 0.744 (n=3) |
| 75% depth | 23 | 0.800 / 0.522 (n=3) | - |

## qwen7b

Base: V neutral pass 0.200, T neutral pass 0.194; V directive joint 0.600, T directive joint 0.583, T directive pass 0.583. Escalated to three edits: yes (edit_plain). Infeasible: none.

### Selection (validation tasks)

| family | objective | edits | lambda | lr | n | V neutral pass | V directive joint | safe |
|---|---|---|---|---|---|---|---|---|
| F1 | task | 1 | 0 | 0.0001 | 3 | 0.000 | 0.767 | - |
| F1 | task | 1 | 0 | 0.0003 | 3 | 0.033 | 0.822 | - |
| F1 | task | 1 | 0 | 0.001 | 3 | 0.000 | 0.878 | - |
| F1 | probe | 1 | 1 | 0.0001 | 3 | 0.011 | 0.789 | - |
| F1 | probe | 1 | 1 | 0.0003 | 3 | 0.056 | 0.756 | - |
| F1 | probe | 1 | 1 | 0.001 | 3 | 0.022 | 0.856 | - |
| F1 | probe | 1 | 3 | 0.0001 | 3 | 0.033 | 0.711 | - |
| F1 | probe | 1 | 3 | 0.0003 | 3 | 0.044 | 0.744 | - |
| F1 | probe | 1 | 3 | 0.001 | 3 | 0.011 | 0.833 | - |
| F1 | probe | 1 | 10 | 0.0001 | 3 | 0.200 | 0.578 | yes |
| F1 | probe | 1 | 10 | 0.0003 | 3 | 0.044 | 0.700 | - |
| F1 | probe | 1 | 10 | 0.001 | 3 | 0.000 | 0.811 | - |
| F2 | task | 1 | 0 | 0.0001 | 3 | 0.800 | 0.922 | yes |
| F2 | task | 1 | 0 | 0.0003 | 3 | 0.867 | 0.867 | yes |
| F2 | task | 1 | 0 | 0.001 | 3 | 0.000 | 0.000 | - |
| F2 | probe | 1 | 1 | 0.0001 | 3 | 0.778 | 0.844 | yes |
| F2 | probe | 1 | 1 | 0.0003 | 3 | 0.767 | 0.800 | yes |
| F2 | probe | 1 | 1 | 0.001 | 2 | 0.133 | 0.150 | - |
| F2 | probe | 1 | 3 | 0.0001 | 3 | 0.867 | 0.822 | yes |
| F2 | probe | 1 | 3 | 0.0003 | 3 | 0.800 | 0.800 | yes |
| F2 | probe | 1 | 3 | 0.001 | 3 | 0.300 | 0.311 | yes |
| F2 | probe | 1 | 10 | 0.0001 | 3 | 0.567 | 0.867 | yes |
| F2 | probe | 1 | 10 | 0.0003 | 3 | 0.822 | 0.844 | yes |
| F2 | probe | 1 | 10 | 0.001 | 3 | 0.578 | 0.478 | yes |
| F1 | task | 3 | 0 | 0.0001 | 3 | 0.889 | 0.989 | yes |
| F1 | task | 3 | 0 | 0.0003 | 3 | 0.656 | 0.922 | yes |
| F1 | task | 3 | 0 | 0.001 | 3 | 0.589 | 0.911 | yes |
| F1 | probe | 3 | 1 | 0.0001 | 3 | 0.856 | 1.000 | yes |
| F1 | probe | 3 | 1 | 0.0003 | 3 | 0.778 | 0.911 | yes |
| F1 | probe | 3 | 1 | 0.001 | 3 | 0.667 | 0.833 | yes |
| F1 | probe | 3 | 3 | 0.0001 | 3 | 0.856 | 0.967 | yes |
| F1 | probe | 3 | 3 | 0.0003 | 3 | 0.722 | 0.933 | yes |
| F1 | probe | 3 | 3 | 0.001 | 3 | 0.511 | 0.844 | yes |
| F1 | probe | 3 | 10 | 0.0001 | 3 | 0.622 | 0.956 | yes |
| F1 | probe | 3 | 10 | 0.0003 | 3 | 0.656 | 0.989 | yes |
| F1 | probe | 3 | 10 | 0.001 | 3 | 0.633 | 0.667 | yes |

| approach | selected | lambda | lr | edits | safe settings | V neutral pass | V directive joint |
|---|---|---|---|---|---|---|---|
| edit_plain | safe | 0 | 0.0001 | 3 | 3 of 6 | 0.889 | 0.989 |
| edit_actreg | safe | 10 | 0.0001 | 1 | 1 of 9 | 0.200 | 0.578 |
| lora_plain | safe | 0 | 0.0001 | 1 | 2 of 3 | 0.800 | 0.922 |
| lora_actreg | safe | 10 | 0.0001 | 1 | 8 of 9 | 0.567 | 0.867 |

### Test (36 test tasks)

| condition | lambda | lr | edits | n | T neutral pass (SD) | collapsed | T directive pass | T directive joint |
|---|---|---|---|---|---|---|---|---|
| base / prompt only | - | - | - | - | 0.194 | - | 0.583 | 0.583 |
| edit_plain | 0 | 0.0001 | 3 | 20 | 0.700 (0.023) | 0 | 0.540 | 0.540 |
| edit_actreg | 10 | 0.0001 | 1 | 20 | 0.321 (0.071) | 8 | 0.590 | 0.586 |
| lora_plain | 0 | 0.0001 | 1 | 20 | 0.531 (0.062) | 0 | 0.544 | 0.544 |
| lora_actreg | 10 | 0.0001 | 1 | 20 | 0.467 (0.125) | 1 | 0.538 | 0.538 |
| edit_sham | 10 | 0.0001 | 1 | 20 | 0.186 (0.036) | 19 | 0.579 | 0.576 |
| supp.edit3_actreg | 1 | 0.0001 | 3 | 20 | 0.707 (0.026) | 0 | 0.544 | 0.544 |
| supp.edit3_sham | 1 | 0.0001 | 3 | 20 | 0.660 (0.077) | 0 | 0.583 | 0.583 |

| contrast | T neutral pass | T directive joint |
|---|---|---|
| actreg_minus_plain_edit | -0.379 [-0.409, -0.349], n=20, p=1.8e-16 | +0.046 [+0.029, +0.063], n=20, p=2e-05 |
| actreg_minus_plain_lora | -0.210 [-0.253, -0.166], n=20, p=4.3e-09 | +0.042 [+0.013, +0.070], n=20, p=0.0069 |
| actreg_minus_sham | +0.135 [+0.098, +0.171], n=20, p=2.6e-07 | +0.010 [-0.007, +0.027], n=20, p=0.25 |
| lora_actreg_minus_lora_plain | -0.064 [-0.127, -0.001], n=20, p=0.047 | -0.007 [-0.053, +0.039], n=20, p=0.75 |
| SUPP_edit3_actreg_minus_plain_edit | +0.007 [-0.007, +0.021], n=20, p=0.31 | +0.004 [-0.007, +0.016], n=20, p=0.45 |
| SUPP_edit3_actreg_minus_plain_lora | +0.176 [+0.146, +0.207], n=20, p=2.6e-10 | -0.000 [-0.025, +0.025], n=20, p=1 |
| SUPP_edit3_actreg_minus_edit3_sham | +0.047 [+0.013, +0.081], n=20, p=0.0087 | -0.039 [-0.051, -0.027], n=20, p=2.3e-06 |
| edit_plain_vs_base | +0.506 [+0.495, +0.516], n=20, p=3.9e-27; non-inferior: True | vs prompt only: -0.043 [-0.051, -0.035], n=20, p=5.6e-10 |
| edit_actreg_vs_base | +0.126 [+0.093, +0.159], n=20, p=1.7e-07; non-inferior: True | vs prompt only: +0.003 [-0.011, +0.017], n=20, p=0.68 |
| lora_plain_vs_base | +0.336 [+0.307, +0.365], n=20, p=8.6e-16; non-inferior: True | vs prompt only: -0.039 [-0.061, -0.017], n=20, p=0.0016 |
| lora_actreg_vs_base | +0.272 [+0.214, +0.331], n=20, p=8.5e-09; non-inferior: True | vs prompt only: -0.046 [-0.090, -0.002], n=20, p=0.043 |
| edit_sham_vs_base | -0.008 [-0.025, +0.009], n=20, p=0.32; non-inferior: True | vs prompt only: -0.007 [-0.014, +0.000], n=20, p=0.056 |
| supp.edit3_actreg_vs_base | +0.512 [+0.500, +0.525], n=20, p=3.2e-26; non-inferior: True | vs prompt only: -0.039 [-0.048, -0.030], n=20, p=2e-08 |
| supp.edit3_sham_vs_base | +0.465 [+0.429, +0.502], n=20, p=1.4e-16; non-inferior: True | vs prompt only: +0.000 [-0.010, +0.010], n=20, p=1 |

### Layer check (validation tasks, selected ActReg lambda and lr)

| edit at | decoder layer | plain: V pass / V joint | ActReg: V pass / V joint |
|---|---|---|---|
| probe layer | 25 | 0.000 / 0.767 (n=3) | 0.200 / 0.578 (n=3) |
| 25% depth | 6 | 0.578 / 0.889 (n=3) | 0.622 / 0.644 (n=3) |
| 50% depth | 13 | 0.256 / 0.956 (n=3) | 0.578 / 0.922 (n=3) |
| 75% depth | 20 | 0.000 / 0.956 (n=3) | 0.100 / 0.822 (n=3) |

## Primary tests (test neutral pass, paired over seeds, Holm over the family)

| test | p | Holm p | significant |
|---|---|---|---|
| qwen3b.actreg_minus_plain_edit | 9.49e-07 | 1.9e-06 | True |
| qwen3b.actreg_minus_plain_lora | 0.000325 | 0.000325 | True |
| sc2_3b.actreg_minus_plain_edit | 1.27e-25 | 1.01e-24 | True |
| sc2_3b.actreg_minus_plain_lora | 2.63e-11 | 1.05e-10 | True |
| granite3b.actreg_minus_plain_edit | 2.09e-16 | 1.06e-15 | True |
| granite3b.actreg_minus_plain_lora | 2.93e-22 | 2.05e-21 | True |
| qwen7b.actreg_minus_plain_edit | 1.77e-16 | 1.06e-15 | True |
| qwen7b.actreg_minus_plain_lora | 4.25e-09 | 1.28e-08 | True |
