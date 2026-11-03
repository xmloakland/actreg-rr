"""Markdown for k_report (K1-K8, runs_factors/DESIGN.md). Pure formatting of the result dict."""
from __future__ import annotations

import subprocess

from . import factors_jobs as J
from . import factors_report as R

READINGS = [
    "Seeds: 700, 701 and 702 wherever a 702 cell exists (the third-seed rule's cells, and trainings "
    "those cells share with another study's cell). Cell means are means over the seeds present, so "
    "some lrs of a curve rest on 3 seeds and others on 2. diag has no third seed. The one 702 cell "
    "excluded by design (non-finite gradient) is listed under Missing and never imputed.",
    "Held / not held is decided on the point estimates, as the K's are written; DESIGN.md states no "
    "interval for them, so every quantity carries a 95% percentile bootstrap over the 36 T tasks "
    "(B = 10000, seed 20261103; tasks resampled jointly across the cells compared), descriptive only. "
    "The selected lr is held fixed inside the bootstrap (selection is on V, the outcome on T).",
    "\"Cells\" in a Spearman or eta-squared means the cell means over seeds (DESIGN.md Analyses: "
    "eta-squared on cell means).",
    "K1: \"non-increasing above 1e-4\" is tested as written in its parenthesis, Spearman(lr, T neutral "
    "pass) < 0 over lr in {1e-4 .. 2e-3}; \"rises from 3e-5 to 5e-4\" as copy-excluded rate at 5e-4 > at "
    "3e-5 (T, directive); \"peaks strictly inside\" as: no lr attaining the maximum T directive joint is "
    "3e-5 or 2e-3 (a tie with an end point fails). The harness joint is the directive-prompt joint.",
    "K2: both ranges are over diag snapshots (the 200-step range uses the four diag lrs at step 200, as "
    "the design's checkpoints-equal-shorter-runs check allows); final edit norm = the snapshot's "
    "`edit_norm` in the training sidecar, mean over seeds; Spearman over the 16 (lr, step) cells.",
    "K3: level = one S5 layer-set (ref, bs4, bs8, F1@probe-3, F1@probe+3, F1@last, F2@all, F2@probe, "
    "F2@last, layer@probe, layer@last); lr is nested in level, so eta-squared of lr within level = "
    "SS_within-level / SS_total and of level = SS_between / SS_total.",
    "K4: a level with no safe lr has no lowest safe lr; it counts as not within 0.10 (the share "
    "among levels with a safe lr is given as well). \"Within 0.10\" = difference <= 0.10 "
    "throughout (K4, K6, K7(a)).",
    "K6: each batch level and ref at their own V-selected lr; batch levels are keyed by the "
    "batch-size-1 lr they were scaled from.",
    "K7(b): \"directive joint >= base + 0.10\" read on T cell means against the base T directive joint; "
    "the same on V is given as a sensitivity. If one-layer LoRA has no such lr in the grid, (b) holds.",
    "K8(b): the drop is base T neutral pass minus full fine-tuning's T neutral pass, at each lr >= 3e-5 "
    "(3e-5 and 1e-4); both must reach 0.15.",
    "Secondary outcomes use actreg3's classifiers imported read-only (they are not in this harness): "
    "copy-excluded refactor = alias.py's `refac` (not exact copy, not strict renamed copy, mean_red > 0); "
    "strict refactor = prim_red > 0 and failacct_ast.account finds code and no interface break.",
]


def commit() -> str | None:
    try:
        return subprocess.run(["git", "-C", J.K.REPO, "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def f(x, nd: int = 3) -> str:
    if x is None:
        return "-"
    if isinstance(x, float):
        return ("%." + str(nd) + "f") % x
    return str(x)


def lr_f(x) -> str:
    return "-" if x is None else J.lr_s(x)


def ci_s(d: dict) -> str:
    return "%s [%s, %s]" % (f(d["value"]), f(d["lo"]), f(d["hi"]))


def v(ok: bool) -> str:
    return "held" if ok else "not held"


def _k1(r: dict) -> list:
    L = ["| model | Spearman(lr, neutral pass), lr >= 1e-4 | copy-excl. 5e-4 minus 3e-5 | peak lr(s) of T joint "
         "| P(boot peak inside) | verdict |", "|---|---|---|---|---|---|"]
    for m, x in r["per_model"].items():
        L.append("| %s | %s | %s | %s | %s | %s |" % (m, ci_s(x["spearman_lr_neutral_pass_lr_ge_1e-4"]),
                 ci_s(x["copyex_rise_5e-4_minus_3e-5"]), ", ".join(J.lr_s(p) for p in x["peak_lrs"]),
                 f(x["p_boot_peak_interior"], 2), v(x["held"])))
    return L + ["", "Models held: %d of 4 (needs >= 3)." % r["n_models_held"]]


def _k2(r: dict) -> list:
    L = ["| model | range on diagonal | range at 200 steps | ratio (< 0.5) | Spearman(edit norm, pass) (<= -0.6) | verdict |",
         "|---|---|---|---|---|---|"]
    for m, x in r["per_model"].items():
        L.append("| %s | %s | %s | %s | %s | %s |" % (m, f(x["range_diagonal"]), f(x["range_200_steps"]),
                 ci_s(x["range_ratio"]), ci_s(x["spearman_edit_norm_neutral_pass"]), v(x["held"])))
    return L + ([""] + [r["note"]] if r.get("note") else [])


def _k3(r: dict) -> list:
    L = ["| model | eta2 lr within level | eta2 level | difference [95% CI] | verdict |", "|---|---|---|---|---|"]
    for m, x in r["per_model"].items():
        L.append("| %s | %s | %s | %s | %s |" % (m, f(x["eta2_lr_within_level"]), f(x["eta2_level"]),
                 ci_s(x["difference"]), v(x["held"])))
    return L


def _k4(r: dict) -> list:
    L = ["| level | lowest safe lr | its T neutral pass | best T neutral pass | best minus chosen [95% CI] | within |",
         "|---|---|---|---|---|---|"]
    for n, x in r["per_level"].items():
        L.append("| %s | %s | %s | %s | %s | %s |" % (n, lr_f(x["lowest_safe_lr"]), f(x.get("t_neutral_pass")),
                 f(x["best_t_neutral_pass"]), ci_s(x["best_minus_chosen"]) if "best_minus_chosen" in x
                 else x.get("note", "-"), x["within"]))
    return L + ["", "Within: %d of %d levels = %s (needs >= 0.80); among levels with a safe lr: %s." % (
        r["n_within"], r["n_levels"], f(r["share"]), f(r["share_among_levels_with_a_safe_lr"]))]


def _k5(r: dict) -> list:
    L = ["| model | probe minus probe-3 | probe minus probe+3 | selected lrs | verdict |", "|---|---|---|---|---|"]
    for m, x in r["per_model"].items():
        L.append("| %s | %s | %s | %s | %s |" % (m, ci_s(x["probe_minus"]["probe-3"]), ci_s(x["probe_minus"]["probe+3"]),
                 x["selected_lrs"], v(x["held"])))
    return L


def _k6(r: dict) -> list:
    L = ["| model | contrast | value [95% CI] |", "|---|---|---|"]
    for m, x in r["per_model"].items():
        for k, d in x.items():
            if k.startswith("bs"):
                L.append("| %s | %s | %s |" % (m, k, ci_s(d)))
        L.append("| %s | selected lrs %s | %s |" % (m, x["selected_lrs"], v(x["held"])))
    return L


def _k7(r: dict) -> list:
    L = ["| model | one-layer | T neutral pass minus all [95% CI] | lowest lift lr (T): one / all | (a) | (b) | (b) on V |",
         "|---|---|---|---|---|---|---|"]
    for m, x in r["per_model"].items():
        for w in ("probe", "last"):
            y = x[w]
            L.append("| %s | F2@%s | %s | %s / %s | %s | %s | %s |" % (m, w, ci_s(y["t_neutral_pass_minus_all"]),
                     lr_f(y["lowest_lift_lr_T"]), lr_f(x["all_layer_lowest_lift_lr_T"]), y["held_a"], y["held_b"],
                     y["sensitivity_V"]["held_b"]))
        L.append("| %s | verdict | | | | | %s |" % (m, v(x["held"])))
    return L


def _k8(r: dict) -> list:
    L = ["Selected: %s. Base T neutral pass %s." % (r["selected"], f(r["base_t_neutral_pass"])), "",
         "| quantity | value [95% CI] |", "|---|---|"]
    for k, d in r["full_minus"].items():
        L.append("| full minus %s, T directive joint (< 0.10) | %s |" % (k, ci_s(d)))
    for lr, d in r["neutral_drop_at_lr"].items():
        L.append("| neutral drop at lr %s (>= 0.15), seeds %s | %s |" % (lr, d["seeds"], ci_s(d)))
    return L + ["", "(a) %s, (b) %s." % (v(r["held_a"]), v(r["held_b"]))]


def _secondary(res: dict) -> list:
    L = ["Cell means under the directive prompt on T, at each set's V-selected lr (all cells in the JSON).", "",
         "| set | lr | seeds | joint | pass&no-refac | fail&refac | fail&no-refac | copy-excl. refac | strict refac | neutral pass |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for study in ("s4", "s5", "fullft"):
        for name, s in R.selected(study, (700, 701, 702)).items():
            c = next(c for c in J.cells(study) if R.set_name(c) == name
                     and (c.spec.lr if c.lr_ref is None else c.lr_ref) == s["lr"])
            x = res["secondary"][c.name]
            L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (name, J.lr_s(s["lr"]), x["seeds"],
                     f(x["joint"]), f(x["pass_norefac"]), f(x["fail_refac"]), f(x["fail_norefac"]), f(x["copyex"]),
                     f(x["strict"]), f(x["neutral_pass"])))
    return L


def markdown(res: dict) -> str:
    i = res["inputs"]
    L = ["# K1-K8: configuration-factor predictions (DESIGN.md, frozen 2026-10-31)", "",
         "Command: `python -m actreg2.k_report --out ../runs_factors/k_report.json` (CPU only). "
         "Harness HEAD at run time %s (the report code is committed together with this report); actreg3 classifiers at %s (%s). Inputs: %s." % (
             i.get("harness_commit"), i["actreg3_commit"], i["actreg3_src"], i["out_dir"]), "",
         "Everything here is exploratory with respect to the registered replication. Two seeds (three "
         "where the rule added one) are few, and are stated as such.", "",
         "## Verdicts", "", "| prediction | verdict |", "|---|---|"]
    L += ["| %s | %s |" % (k.upper(), v(ok)) for k, ok in res["held"].items()]
    L += ["", "## Readings", ""] + ["- " + r for r in READINGS]
    for k, fn in (("k1", _k1), ("k2", _k2), ("k3", _k3), ("k4", _k4), ("k5", _k5), ("k6", _k6),
                  ("k7", _k7), ("k8", _k8)):
        L += ["", "## %s: %s" % (k.upper(), v(res[k]["held"])), ""] + fn(res[k])
    L += ["", "## Secondary outcomes", ""] + _secondary(res)
    L += ["", "## Missing", ""]
    L += ["- %s (%s): seed 702 absent%s" % (m["cell"], m["train_key"], ", excluded by design (non-finite "
          "gradient), no replacement, not imputed" if m["excluded_by_design"] else "") for m in res["missing_third_seed"]] \
        or ["- none"]
    return "\n".join(L) + "\n"
