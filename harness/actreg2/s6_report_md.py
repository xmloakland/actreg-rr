"""Markdown for s6_report (DESIGN_s6.md v2). Pure formatting of the result dict."""
from __future__ import annotations

from . import factors_jobs as J

READINGS = [
    "Seeds 700 and 701. The s6 third-seed rule (seed 702 for the S6-2 contrast only if its CI "
    "straddles 0) ran no cell; the few seed-702 cells that exist for s6 keys are trainings shared with "
    "s4 / s5 third seeds (all, last1) and are not used, so that every arm rests on the same two seeds.",
    "Hierarchical bootstrap (B = 10000, seed 20261103): per replicate the 36 T tasks are resampled once "
    "and the 2 seeds once, both shared by every arm and both models (paired across arms); the 3 random "
    "draws are resampled with replacement per (model, k). Within a replicate an arm = mean over the "
    "resampled draws of the mean over the resampled seeds of the task-weighted mean. The selected lr of "
    "every layer set is held fixed (selection is on V, the outcome on T).",
    "A layer set with no safe lr enters at its lower lr (3e-4), as the design says (intention to treat).",
    "S6-2: Gap pooled = the equal-weight mean of Gap(1), Gap(3) on qwen3b and sc2_3b; held = 95% CI lower "
    "bound > 0, not held = upper bound < 0, otherwise not resolved.",
    "S6-3: held when the 90% CI of Gap(10) lies within +-0.15 on both models; otherwise \"not resolved\", "
    "literally as written, also when an interval lies wholly outside the band.",
    "k*: the curve includes k = 0 (the base model); \"within 0.10\" is |value - all| <= 0.10; \"from which\" "
    "includes k itself; when no k qualifies k* = all (counted as > 10). S6-1 and S6-4 are decided on the "
    "point estimates; the bootstrap is shown beside them.",
    "S6-5: every arm at every k (top-k, last-k, random-k as its mean over draws, all) against the base T "
    "neutral pass - 0.10; single random draws below the line are listed but do not decide.",
    "Floor: a k where top(k) and random(k) are both within 0.05 of base (point estimates).",
    "Depth reading (v2): Spearman(rank, depth) <= -0.8, or top-k equal to the last k layers, makes Gap read "
    "as \"deepest-k vs random-k\"; then no claim is made that the probe, rather than depth, selects layers.",
    "Stability (v2): where probe_boot's mean Jaccard at k < 0.5 the top-k arm is \"an arbitrary k-set from "
    "near-tied layers\", not probe-selected.",
    "Resolution (memo): the minimum detectable Gap is about 0.15-0.18; a Gap whose 95% CI covers 0 is "
    "reported as not resolved, never as equal.",
]


def f(x, nd: int = 3) -> str:
    if x is None:
        return "-"
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, (int, float)):
        return ("%." + str(nd) + "f") % x
    return str(x)


def ci(d: dict, ninety: bool = False) -> str:
    s = "%s [%s, %s]" % (f(d["value"]), f(d["lo"]), f(d["hi"]))
    return s + (" (90%% [%s, %s])" % (f(d["lo90"]), f(d["hi90"])) if ninety else "")


def kst(d: dict) -> str:
    v = "all" if d["value"] is None else "%g" % d["value"]
    dist = ", ".join("%s: %.2f" % (k, p) for k, p in sorted(d["dist"].items(), key=lambda t: (t[0] == "all", float(t[0]) if t[0] != "all" else 0)))
    return "%s (P(k* <= 10) = %.2f; %s)" % (v, d["p_le_10"], dist)


def arm_label(w: dict, k: int) -> str:
    x = w["per_k"][k]
    if x["arbitrary"]:
        return "top-%d = an arbitrary k-set from near-tied layers (Jaccard %.2f)" % (k, x["mean_jaccard"])
    return "top-%d (Jaccard %.2f)" % (k, x["mean_jaccard"])


def gap_label(w: dict, k: int) -> str:
    return "deepest-k vs random-k" if w["per_k"][k]["depth_reading"] else "probe-ranked vs random-k"


def _curves(m: str, r: dict) -> list:
    L = []
    for name, c in r["curves"].items():
        L += ["", "%s, T %s (base %s, all %s):" % (m, name.replace("_", " "), f(c["base"]), f(c["all"])), "",
              "| k | top | last | random (draws) |", "|---|---|---|---|"]
        for k in J.S6_KS:
            rd = c.get("random%d" % k)
            draws = ", ".join(f(x) for x in c.get("random%d_draws" % k, []))
            L.append("| %d | %s | %s | %s |" % (k, f(c["top%d" % k]), f(c.get("last%d" % k)),
                                              "-" if rd is None else "%s (%s)" % (f(rd), draws)))
    return L


def _gaps(m: str, r: dict, w: dict) -> list:
    L = ["", "| k | Gap(k) [95%] (90%) | reads as | top-k arm | draw overlap with top-k | floor | Gap_last(k) [95%] |",
         "|---|---|---|---|---|---|---|"]
    for k in J.S6_KS:
        g = r["gap"].get(k) or r["gap"].get(str(k))
        gl = r["gap_last"].get(k) or r["gap_last"].get(str(k))
        L.append("| %d | %s | %s | %s | %s | %s | %s |" % (
            k, "-" if g is None else ci(g, True), gap_label(w, k) if g else "-", arm_label(w, k),
            w["per_k"][k]["draw_overlap"] or "-", r["floor"].get(k, "-") if k in r["floor"] else "-",
            "-" if gl is None else ci(gl) if gl else "-"))
    L += ["", "k* top: %s. k* random: %s." % (kst(r["kstar_top"]), kst(r["kstar_random"])),
          "all - top(1): %s; all - random(1): %s." % (ci(r["all_minus_top1"]), ci(r["all_minus_random1"]))]
    return L


def _lrs(sel: dict) -> list:
    L = ["| set | selected lr | safe |", "|---|---|---|"]
    for m, d in sel["lrs"].items():
        for n, v in d.items():
            L.append("| %s | %s | %s |" % (n, J.lr_s(v["lr"]), "nothing safe (enters at lower lr)" if v["safe"] is False else v["safe"]))
    return L


def _predictions(p: dict) -> list:
    L = ["| prediction | verdict | basis |", "|---|---|---|"]
    L.append("| S6-1 more layers | %s | per model (all - k=1 >= 0.10, top and random): %s |" % (p["S6-1"]["verdict"], p["S6-1"]["per_model"]))
    L.append("| S6-2 confirmatory | %s | pooled Gap(1,3) %s |" % (p["S6-2"]["verdict"], ci(p["S6-2"]["pooled_gap"])))
    L.append("| S6-3 equivalence at k=10 | %s | 90%% CI within +-0.15: %s |" % (p["S6-3"]["verdict"], p["S6-3"]["per_model"]))
    L.append("| S6-4 levelling off | %s | k* top <= 10: %s |" % (p["S6-4"]["verdict"], p["S6-4"]["per_model"]))
    s5 = {m: {k: round(v, 3) for k, v in x["violations"].items()} for m, x in p["S6-5"]["per_model"].items()}
    L.append("| S6-5 safety | %s | arms below base - 0.10: %s |" % (p["S6-5"]["verdict"], s5))
    return L


def s62_wording(res: dict) -> str:
    """How the S6-2 contrast reads under the depth and stability rules."""
    parts = []
    for m, w in res["wording"].items():
        labs = ["k=%d: %s, %s" % (k, gap_label(w, k), "arbitrary k-set" if w["per_k"][k]["arbitrary"] else "stable top-k")
                for k in (1, 3)]
        parts.append("%s (%s)" % (m, "; ".join(labs)))
    return ("S6-2 wording: the pooled contrast combines " + " and ".join(parts) + ". Where the top-k arm is an "
            "arbitrary k-set, Gap compares near-tied layers chosen by a noisy ranking with random layers, not a "
            "probe-selected set.")


def markdown(res: dict) -> str:
    i, sel = res["inputs"], res["selected"]
    L = ["# s6: probe-ranked layer selection (DESIGN_s6.md v2, frozen 2026-10-31)", "",
         "Command: `python -m actreg2.s6_report --out ../runs_factors/s6_report.json` (CPU only). Harness HEAD at run "
         "time %s (the report code is committed together with this report); inputs %s; seeds %s; hierarchical bootstrap B = %d, seed %d." % (i.get("harness_commit"), i["out_dir"],
                                                                             i["seeds"], i["b"], i["boot_seed"]), "",
         "## Verdicts (at the selected lr)", ""] + _predictions(res["predictions"])
    L += ["", s62_wording(res)]
    L += ["", "## Readings", ""] + ["- " + r for r in READINGS]
    L += ["", "## How the claim reads", ""]
    for m, w in res["wording"].items():
        L.append("- %s: Spearman(rank, depth) = %s, so Gap reads as \"%s\"; top-k equals last-k at k = %s; "
                 "mean Jaccard by k: %s." % (m, f(w["spearman_rank_vs_depth"]), w["gap_reads_as"],
                                             [k for k, x in w["per_k"].items() if x["top_equals_last"]] or "none",
                                             {k: round(x["mean_jaccard"], 2) for k, x in w["per_k"].items()}))
    L += ["", "## Selected lr per layer set", ""] + _lrs(sel)
    for m, r in sel["per_model"].items():
        L += ["", "## %s: Gap, Gap_last, k*" % m] + _gaps(m, r, res["wording"][m])
        L += ["", "### %s: curves (point estimates)" % m] + _curves(m, r)
    L += ["", "## Sensitivity: both lrs unselected", ""]
    for lr, a in res["unselected"].items():
        p = res["sensitivity_predictions"][lr]
        L += ["### lr %s" % lr, "", "Pooled Gap(1,3): %s." % ci(a["pooled_gap_1_3"]), ""] + _predictions(p) + [""]
        for m, r in a["per_model"].items():
            L.append("- %s: Gap %s; k* top %s, random %s." % (m, {k: ci(g) for k, g in r["gap"].items()},
                                                             kst(r["kstar_top"]), kst(r["kstar_random"])))
        L.append("")
    t = res["third_seed"]
    L += ["## Third-seed rule (v2)", "", "Fires (pooled S6-2 95%% CI straddles 0): %s. Seed-702 s6 contrast cells "
          "present: %s.%s" % (t["fires"], t["s6_contrast_cells_with_seed_702"] or "none",
                              " " + t["note"][0].upper() + t["note"][1:] + "." if t["note"] else "")]
    return "\n".join(L) + "\n"
