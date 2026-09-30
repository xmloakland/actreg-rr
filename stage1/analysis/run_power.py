"""Write stage1/analysis/results/{power.json,POWER.md} from paper-1 per-seed data."""
import json, os
import numpy as np
import pandas as pd
import power as P

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")

# (label, a, b, prompt, metric, SESOI).  SESOIs are fixed here, before any paper-2 data.
CONTRASTS = [
    ("anchor: ActReg - task-only, neutral pass", "actreg", "task_only", "neutral", "pass", 0.15),
    ("placebo: ActReg - sham, neutral pass", "actreg", "sham", "neutral", "pass", 0.15),
    ("H4: ActReg - prompt-only, directive joint", "actreg", "base", "directive", "joint", 0.10),
    ("family: task-only - prompt-only, directive joint", "task_only", "base", "directive",
     "joint", 0.10),
    ("regularizer under directive: ActReg - task-only, joint", "actreg", "task_only",
     "directive", "joint", 0.10),
    ("write-alone: ActReg - base, neutral mean-LCOM4", "actreg", "base", "neutral",
     "mean_red", 0.05),
]
SOURCES = [("repro8", "qwen3b"), ("confirm3", "qwen3b"), ("confirm3", "qwen7b"),
           ("confirm3", "sc2_3b"), ("confirm3", "granite3b")]
ALPHA = 0.05 / 4   # Holm worst case over the four families of paper-2 primary tests


def main():
    os.makedirs(OUT, exist_ok=True)
    df = P.load(os.path.join(HERE, "..", "data", "p1_cells.csv"))
    rows = []
    for label, a, b, prompt, metric, sesoi in CONTRASTS:
        for src, model in SOURCES:
            d = P.seed_diffs(df, src, model, a, b, prompt, metric).astype(float)
            n, sd = len(d), float(d.std(ddof=1))
            sdu = P.sd_upper(sd, n)
            rows.append({
                "contrast": label, "source": src, "model": model, "n_seeds": n,
                "mean": float(d.mean()), "sd": sd, "sd_upper80": sdu, "sesoi": sesoi,
                "n_pos": int((d > 0).sum()),
                "n_at_sesoi": P.n_required(sesoi, sdu, alpha=ALPHA) if sdu > 0 else None,
                "power_at_8": P.power_paired(sesoi, sdu, 8, alpha=ALPHA),
                "power_at_12": P.power_paired(sesoi, sdu, 12, alpha=ALPHA),
            })
    # Pooled seed SD across every model with >=3 seeds (the planning SD for new arms).
    t = pd.DataFrame(rows)
    pooled = (t.assign(v=(t.n_seeds - 1) * t.sd ** 2).groupby("contrast")
               .apply(lambda g: float(np.sqrt(g.v.sum() / (g.n_seeds - 1).sum())),
                      include_groups=False))
    # Interaction / equivalence planning for the family question: is the anchor the same
    # size in a second intervention family?  Difference of two independent seed means,
    # so the per-seed SD of the difference is sqrt(2) * anchor SD.
    anchor_sd = pooled["anchor: ActReg - task-only, neutral pass"]
    inter = {}
    for bound in (0.10, 0.15, 0.20):
        inter[f"tost_bound_{bound}"] = P.tost_n_required(np.sqrt(2) * anchor_sd, bound)
    for delta in (0.15, 0.25):
        inter[f"interaction_delta_{delta}"] = P.n_required(delta, np.sqrt(2) * anchor_sd,
                                                           alpha=ALPHA)
    # Per-run collapse formulation of the anchor (preserve = neutral pass within a margin of
    # the untouched base), with margin sensitivity.
    collapse = []
    for margin in (0.10, 0.20, 0.30):
        for src, model in SOURCES:
            r = {"margin": margin, "source": src, "model": model}
            for arm in ("actreg", "sham", "task_only"):
                f = P.preserve_flags(df, src, model, arm, margin)
                r[arm] = f"{int(f.sum())}/{len(f)}"
            collapse.append(r)
    fisher = {f"{p1:.2f}_vs_{p0:.2f}": P.fisher_n_required(p1, p0, alpha=ALPHA)
              for p1, p0 in [(0.85, 0.20), (0.80, 0.40), (0.70, 0.40)]}
    # Gate-rate sweep (Qwen-3B, n=10 runs at the selective 0.19 and saturated 0.93 rates).
    sw = P.load_sweep(os.path.join(HERE, "..", "data", "gate_sweep_runs.csv"))
    sweep = {}
    for label, d, sesoi in [
        ("gate x direction DiD", P.did_runs(sw, "qwen3b"), 0.20),
        ("ActReg - sham @0.19", P.sweep_runs(sw, "qwen3b", "actreg", "0.19")
         - P.sweep_runs(sw, "qwen3b", "sham", "0.19"), 0.15),
        ("ActReg - task-only @0.19", P.sweep_runs(sw, "qwen3b", "actreg", "0.19")
         - P.sweep_runs(sw, "qwen3b", "task_only", "0.19"), 0.15),
        ("sham - task-only @0.19", P.sweep_runs(sw, "qwen3b", "sham", "0.19")
         - P.sweep_runs(sw, "qwen3b", "task_only", "0.19"), 0.15),
    ]:
        d = d.dropna()
        sd = float(d.std(ddof=1)); sdu = P.sd_upper(sd, len(d))
        sweep[label] = {"n": len(d), "mean": float(d.mean()), "sd": sd, "sd_upper80": sdu,
                        "n_pos": int((d > 0).sum()), "sesoi": sesoi,
                        "n_at_sesoi": P.n_required(sesoi, sdu, alpha=ALPHA),
                        "n_at_half_observed": P.n_required(d.mean() / 2, sdu, alpha=ALPHA)}
    collapse_sweep = {f"{arm}@{t}": f"{int((P.sweep_runs(sw, 'qwen3b', arm, t) < 0.25).sum())}"
                      f"/{len(P.sweep_runs(sw, 'qwen3b', arm, t))}"
                      for arm in ("actreg", "sham", "task_only") for t in ("0.19", "0.93")}
    res = {"alpha": ALPHA, "collapse": collapse, "sweep": sweep,
           "sweep_collapse_lt_0.25": collapse_sweep, "fisher_runs_per_arm": fisher, "power_target": 0.9, "rows": rows,
           "pooled_sd": pooled.to_dict(), "family_interaction": inter}
    json.dump(res, open(os.path.join(OUT, "power.json"), "w"), indent=1)

    L = ["# Paper-2 sample-size planning (generated by `run_power.py`; do not edit)", "",
         f"Two-sided paired t over seeds, alpha = {ALPHA:.4f} (0.05 / 4, Holm worst case), "
         "power 0.90, seed SD at its one-sided 80% upper bound.", "",
         "| contrast | data | seeds | mean | SD | SD ub | +/n | SESOI | n needed | power@8 | power@12 |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['contrast']} | {r['source']}/{r['model']} | {r['n_seeds']} | "
                 f"{r['mean']:+.3f} | {r['sd']:.3f} | {r['sd_upper80']:.3f} | "
                 f"{r['n_pos']}/{r['n_seeds']} | {r['sesoi']:.2f} | {r['n_at_sesoi']} | "
                 f"{r['power_at_8']:.2f} | {r['power_at_12']:.2f} |")
    L += ["", "## Pooled seed-level SD per contrast (all sources)", ""]
    L += [f"- {k}: {v:.3f}" for k, v in pooled.items()]
    L += ["", "## Family question: anchor in a second intervention family", "",
          "Anchor SD of a between-family difference = sqrt(2) x pooled anchor SD "
          f"= {np.sqrt(2) * anchor_sd:.3f}.", ""]
    L += [f"- {k}: {v} seeds per family" for k, v in inter.items()]
    L += ["", "## Anchor as a per-run collapse rate", "",
          "A run *preserves* correctness if its neutral pass >= base neutral pass - margin.",
          "", "| margin | data | ActReg | sham | task-only |", "|---|---|---|---|---|"]
    L += [f"| {r['margin']:.2f} | {r['source']}/{r['model']} | {r['actreg']} | {r['sham']} | "
          f"{r['task_only']} |" for r in collapse]
    L += ["", "One-sided Fisher exact, same alpha, power 0.90 -- runs per arm:", ""]
    L += [f"- preserve rate {k.replace('_vs_', ' vs ')}: {v}" for k, v in fisher.items()]
    L += ["", "## Gate-rate sweep contrasts (Qwen-3B, 10 runs)", "",
          "| contrast | n | mean | SD | SD ub | +/n | SESOI | n at SESOI | n at half observed |",
          "|---|---|---|---|---|---|---|---|---|"]
    L += [f"| {k} | {v['n']} | {v['mean']:+.3f} | {v['sd']:.3f} | {v['sd_upper80']:.3f} | "
          f"{v['n_pos']}/{v['n']} | {v['sesoi']:.2f} | {v['n_at_sesoi']} | "
          f"{v['n_at_half_observed']} |" for k, v in sweep.items()]
    L += ["", "Runs with pass < 0.25 (paper 1's collapse definition): " +
          ", ".join(f"{k} {v}" for k, v in collapse_sweep.items())]
    open(os.path.join(OUT, "POWER.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
