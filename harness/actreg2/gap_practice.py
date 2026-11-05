"""K-B: practitioners' selection criteria as baselines (design: runs_gap/practice/DESIGN.md,
tag practice-design-v1). CPU only; reads the run trees, writes runs_gap/practice/.

    python -X utf8 -m actreg2.gap_practice            (from harness/)

The paper's criterion comparison (harness/analysis/rule_compare.py) is run twice, unchanged in
code: (1) as is, checked against the stored rule_compare.json; (2) with P-default appended to
the rule lists and with the sidecar loss reader replaced by the late-loss reader, so that the
R-loss machinery (tie order, NaN handling, bootstrap draws) yields P-loss-late. New rows are
appended at the end of every rule list, so the random draws seen by the existing rows are those
of run (1). PB1-PB3 are then evaluated as the design writes them.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

from . import config as K

ANALYSIS = os.path.join(K.HARNESS, "analysis")
OUT_DIR = os.path.join(K.REPO, "runs_gap", "practice")
STORED = os.path.join(ANALYSIS, "rule_compare.json")
DEFAULT_LR = 2e-4                 # QLoRA's LoRA learning rate (Dettmers et al. 2023)
LATE_FROM = 5                     # loss_trace_every20 index of step 100
NEW = "P-default"
LATE = "P-loss-late"              # R-loss's rows of run (2)
DEFS = {NEW: "the default setting, no search: the grid rate nearest 2e-4 on a log scale (ties to the "
             "lower rate), the smallest lambda stored at it, one edit; no pick where that rate is absent",
        LATE: "lowest smoothed late training task loss: per run the mean of loss_trace_every20[5:] "
              "(steps 100-180) and loss_final (step 199), averaged over the candidate's runs"}


def _modules():
    if ANALYSIS not in sys.path:
        sys.path.insert(0, ANALYSIS)
    import rule_compare as RC
    import rule_compare_data as D
    import rule_compare_oos_table as OT
    import rule_compare_rules as R
    return RC, D, R, OT


# =========================================================================== the two criteria
def default_rate(rates) -> float | None:
    """The rate nearest DEFAULT_LR on a log scale; ties to the lower rate."""
    rates = sorted(set(rates))
    if not rates:
        return None
    return min(rates, key=lambda r: (round(abs(math.log(r / DEFAULT_LR)), 12), r))


def r_default(S: list, ctx: dict) -> dict | None:
    """P-default: fixed setting at the default rate (reads nothing from V, T or the logs)."""
    lr = default_rate(s["lr"] for s in S)
    hits = [s for s in S if not s["three"] and s["lr"] == lr]
    return min(hits, key=lambda s: s["lam"]) if hits else None


def late_loss(trace: list | None, final: float | None) -> float:
    """Mean task loss over steps >= 100: trace[5:] plus the final step; NaN if not logged."""
    vals = list(trace or [])[LATE_FROM:] + ([final] if final is not None else [])
    vals = [float(v) for v in vals if v is not None]
    return float(sum(vals) / len(vals)) if trace and vals else float("nan")


def late_loss_reader(cache: dict):
    """A drop-in for rule_compare_data.loss_final(adapters_dir, arm) returning the late loss."""
    def read(adapters_dir: str, arm: str) -> float:
        p = os.path.join(adapters_dir, arm + ".json")
        if p not in cache:
            val = float("nan")
            if os.path.exists(p):
                with open(p, encoding="utf-8") as fh:
                    diag = json.load(fh).get("diag")
                if isinstance(diag, dict):
                    val = late_loss(diag.get("loss_trace_every20"), diag.get("loss_final"))
            cache[p] = val
        return cache[p]
    return read


# =========================================================================== runs
def run_reference() -> dict:
    RC, _, _, _ = _modules()
    res, _ = RC.build()
    return res


def run_practice() -> dict:
    """rule_compare.build() with P-default appended and the late-loss reader in place."""
    RC, D, R, OT = _modules()
    saved = (list(R.RULES), list(R.PICKERS), list(R.OOS_RULES), list(OT.RULES), list(OT.ROWS),
             D.loss_final, dict(D._LOSS))
    try:
        R.RULES.append(NEW)
        R.PICKERS.append(NEW)
        R.OOS_RULES.append(NEW)
        OT.RULES.append(NEW)
        OT.ROWS.append(NEW)
        R.FUNCS[NEW] = r_default
        R.DEFINITIONS[NEW] = DEFS[NEW]
        late = late_loss_reader({})
        D.loss_final = late
        import rule_compare_oos as O
        O.D.loss_final = late
        D._LOSS.clear()
        res, _ = RC.build()
    finally:
        R.RULES[:], R.PICKERS[:], R.OOS_RULES[:], OT.RULES[:], OT.ROWS[:] = saved[:5]
        D.loss_final = saved[5]
        D._LOSS.clear()
        D._LOSS.update(saved[6])
        R.FUNCS.pop(NEW, None)
        R.DEFINITIONS.pop(NEW, None)
    return res


# =========================================================================== evaluation
def in_sample_rows(res: dict, rule: str) -> list:
    """(model, group, pick) of a rule over the multi-candidate groups."""
    RC, _, _, _ = _modules()
    return [(m, n, g["rules"][rule]) for m, n, g in RC.multi_groups(res)]


def reproduces(ref: dict, stored: dict) -> dict:
    """Run (1)'s in-sample summary and out-of-sample pooled rows against the stored file."""
    bad = []
    for r, v in stored["summary"]["rules"].items():
        w = ref["summary"]["rules"].get(r, {})
        for k, x in v.items():
            if isinstance(x, (int, float)) and abs(float(x) - float(w.get(k, float("nan")))) > 1e-9:
                bad.append("summary.%s.%s" % (r, k))
    sp, rp = stored["confirm_oos"]["outcomes"]["pooled"], ref["confirm_oos"]["outcomes"]["pooled"]
    for r, v in sp.items():
        for k, x in (v or {}).items():
            if isinstance(x, (int, float)) and abs(float(x) - float((rp.get(r) or {}).get(k, float("nan")))) > 1e-9:
                bad.append("oos.pooled.%s.%s" % (r, k))
    return {"ok": not bad, "mismatches": bad[:40]}


def pb1(prac: dict) -> dict:
    rows = []
    for (m, n, late), (_, _, prop) in zip(in_sample_rows(prac, "R-loss"), in_sample_rows(prac, "R-proposed")):
        rows.append({"model": m, "group": n, "late_lr": None if late is None else late["lr"],
                     "proposed_lr": prop["lr"],
                     "at_least_as_high": late is not None and late["lr"] >= prop["lr"],
                     "strictly_higher": late is not None and late["lr"] > prop["lr"]})
    k = sum(r["at_least_as_high"] for r in rows)
    return {"n_groups": len(rows), "n_at_least_as_high": k,
            "n_strictly_higher": sum(r["strictly_higher"] for r in rows),
            "held": k >= 5, "threshold": ">= 5 of 10", "rows": rows}


def pb2(prac: dict) -> dict:
    s = prac["summary"]["rules"]
    late, prop = s["R-loss"], s["R-proposed"]
    d_unsafe = late["unsafe_T"] - prop["unsafe_T"]
    d_pass = prop["mean_T_neutral"] - late["mean_T_neutral"]
    return {"unsafe_late": late["unsafe_T"], "unsafe_proposed": prop["unsafe_T"],
            "mean_T_pass_late": late["mean_T_neutral"], "mean_T_pass_proposed": prop["mean_T_neutral"],
            "extra_unsafe": d_unsafe, "pass_gap": d_pass,
            "held": d_unsafe >= 2 and d_pass >= 0.05 - 1e-12,
            "threshold": ">= 2 more unsafe groups and mean T pass >= 0.05 lower"}


def pb3(prac: dict) -> dict:
    groups = prac["confirm_oos"]["outcomes"]["groups"]
    rows = []
    for g, o in groups.items():
        d, low = o["rules"].get(NEW), o["rules"].get("R-lowlr-safe")
        rows.append({"group": g, "default": None if d is None else {k: d[k] for k in ("lr", "lam", "T_neutral", "unsafe_T", "source")},
                     "lowlr_safe": None if low is None else {k: low[k] for k in ("lr", "lam", "T_neutral", "unsafe_T", "source")}})
    both = [r for r in rows if r["default"] and r["lowlr_safe"]]
    out = {"n_groups": len(rows), "n_covered": len(both), "threshold": "covered >= 8; pass gap >= 0.03 and "
           "unsafe(default) >= unsafe(lowest safe lr)", "rows": rows}
    if len(both) < 8:
        out.update({"held": None, "verdict": "not evaluable",
                    "uncovered": [r["group"] for r in rows if not r["default"]]})
        return out
    md = sum(r["default"]["T_neutral"] for r in both) / len(both)
    ml = sum(r["lowlr_safe"]["T_neutral"] for r in both) / len(both)
    ud, ul = (sum(r[k]["unsafe_T"] for r in both) for k in ("default", "lowlr_safe"))
    out.update({"mean_T_pass_default": md, "mean_T_pass_lowlr_safe": ml, "pass_gap": ml - md,
                "unsafe_default": ud, "unsafe_lowlr_safe": ul,
                "held": (ml - md) >= 0.03 - 1e-12 and ud >= ul,
                "uncovered": [r["group"] for r in rows if not r["default"]]})
    return out


def rows_of(res: dict, rules: list) -> dict:
    """In-sample summary and out-of-sample pooled rows of the named rules."""
    oos = res["confirm_oos"]["outcomes"]
    return {r: {"in_sample": res["summary"]["rules"].get(r),
                "oos_pooled": oos["pooled"].get(r),
                "oos_same_source_pooled": oos["same_source"]["pooled"].get(r)} for r in rules}


def main(argv: list | None = None) -> int:
    from . import gap_practice_md as MD
    os.makedirs(OUT_DIR, exist_ok=True)
    log = open(os.path.join(OUT_DIR, "log.txt"), "a", encoding="utf-8")
    say = lambda m: (print(m, flush=True), log.write("[%s] %s\n" % (time.strftime("%H:%M:%S"), m)), log.flush())  # noqa: E731
    say("START gap_practice; commit %s" % MD.commit())
    with open(STORED, encoding="utf-8") as fh:
        stored = json.load(fh)
    ref = run_reference()
    rep = reproduces(ref, stored)
    say("reference run reproduces stored rule_compare.json: %s" % rep["ok"])
    prac = run_practice()
    same = reproduces(prac, stored)
    res = {"design": "runs_gap/practice/DESIGN.md (tag practice-design-v1)", "commit": MD.commit(),
           "definitions": DEFS, "reference_reproduces_stored": rep,
           "existing_rows_unchanged_in_practice_run": {
               "ok": all(m.startswith(("summary.R-loss", "oos.pooled.R-loss")) or m.endswith(("best_T_joint", "best_T_pass"))
                         for m in same["mismatches"]),
               "note": "allowed: R-loss rows (they are P-loss-late in this run) and the 'best on T' tallies, which "
                       "count ties against the whole rule set and so change when rows are added",
               "mismatches": same["mismatches"]},
           "rows": {"reference": rows_of(ref, ["R-proposed", "R-lowlr-safe", "R-loss", "R-inherited", "R-none"]),
                    "practice": {LATE: rows_of(prac, ["R-loss"])["R-loss"], NEW: rows_of(prac, [NEW])[NEW]}},
           "picks": MD.picks_table(prac, ref, NEW),
           "PB1": pb1(prac), "PB2": pb2(prac), "PB3": pb3(prac)}
    with open(os.path.join(OUT_DIR, "report.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, default=str)
    with open(os.path.join(OUT_DIR, "report.md"), "w", encoding="utf-8") as fh:
        fh.write(MD.markdown(res))
    for p in ("PB1", "PB2", "PB3"):
        say("%s held: %s" % (p, res[p]["held"]))
    say("END exit 0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
