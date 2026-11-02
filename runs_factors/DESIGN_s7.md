# s7: single-layer sweep (frozen 2026-11-02, before any s7 cell ran; tag s7-design-v1)

Question (the author's, 2026-11-02, after s6): why did probe-ranked layers not beat random layers,
why are the deepest layers worst, and why is StarCoder2's top probe layer (decoder layer 20) so
fragile? Three explanations were offered before this study, each untested:
(E1) a high probe AUC marks where cohesion is readable, not where training helps;
(E2) the last layers write straight into the next-token choice, so changing them breaks outputs;
(E3) a layer where the name-independent (alpha-renamed, C2) probe AUC rises fastest is where that
     representation is being formed, and training such a layer disturbs everything after it.

Everything not stated here is as in `DESIGN.md` (Common; outcomes) and `DESIGN_s6.md` (ranking).

## Arms
LoRA r8 alpha 16 on one decoder layer d, for every d of qwen3b (36) and sc2_3b (30); lr 3e-4 (the
lr s6's selection rule chose for most layer sets); 200 steps, batch 1; seed 700 only; T tasks, both
prompts. No lr selection (one lr). Cells already run in s6 at this lr and seed (top1, last1, the
three random single layers) are shared by key, not rerun.

## Layer measures (from runs_factors/probe_rank/<model>.json, fixed before this design)
AUC(d) = mean C0 AUC at decoder layer d; C2(d) = mean alpha-renamed AUC; C2 gain(d) = C2(d) -
C2(d-1) (C2(-1) = 0.5); depth(d) = d / (n_layers - 1).

## Outcomes per layer
T neutral pass (safety), T directive joint (usefulness), both against the base model's T values.
Harm(d) = base T neutral pass - T neutral pass(d).

## Predictions (each reported held / not held; Spearman over layers, permutation p, 10,000 perms)
S7-1 (E1): |Spearman(AUC(d), T directive joint(d))| < 0.3 on both models.
S7-2 (E2): the mean T neutral pass of the last 3 layers is below the median layer's on both models.
S7-3 (E3): Spearman(C2 gain(d), Harm(d)) > 0.3 on both models and is larger than Spearman(AUC(d),
     Harm(d)) on both models.
S7-4 (replication of the s6 lead): sc2_3b layer 20's Harm is in the top quarter of its 30 layers.
     Not independent: layer 20 at this lr and seed is the s6 top1 cell (shared key); stated so.
Resolution: one seed and 36 tasks; a single layer's rate has a binomial SE of about 0.08, so
per-layer differences below about 0.2 are not read; only the across-layer correlations are tested.
Depth is a confound for S7-1 and S7-3 (AUC and C2 rise with depth): partial Spearman controlling for
depth is reported next to each, as a sensitivity analysis, not a prediction.
