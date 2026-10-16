"""Second confirmatory round, Qwen2.5-Coder-7B only (actreg2.confirm2).

Why. In the first round (actreg2.confirm) the rule tried three edits for an approach only
when that approach had no safe single-edit setting. On qwen7b one single-edit ActReg setting
equalled the base model (0.20) and counted as safe, so the test compared ONE edit with
ActReg against THREE plain edits. The rule is revised here and fixed before any run of
this round; the first-round tests stand as reported.

Design (fixed before the runs; written to <out>/DESIGN2.json at the first launch and
checked on every later launch):
  model        qwen7b only
  approaches   small edit, plain; small edit, ActReg; plain LoRA (baseline)
  where        the same four options for the plain edit and for ActReg:
               one edit at the probe layer, at 50 % of the depth, at 25 % of the depth;
               three edits (the layers of the first round)
  grid         lr {1e-4, 3e-4}; lambda {1, 3, 10} (ActReg); LoRA lr {1e-4, 3e-4}
  selection    seeds 410-412, validation tasks V (first 30 of the 66)
  rule         a setting is safe if its mean V neutral pass >= base - 0.05; among the safe
               settings of an approach, over ALL its options, the highest mean V directive
               joint-win; ties: smaller lambda, lower lr, then the earlier option in the
               order above. No safe setting: highest V neutral pass, flagged.
  test         seeds 600-619, test tasks T (last 36): the selected plain edit, the selected
               edit with ActReg, the sham at the ActReg setting, the selected plain LoRA
  primary      two tests on T neutral pass, paired over seeds, two-sided t, Holm over two:
               (a) ActReg - plain edit, (b) ActReg - plain LoRA
  secondary    each selected setting minus the base model (non-inferiority, margin 0.05);
               directive joint-win minus the directive prompt alone; ActReg - sham

Not included, to limit the cost: lr 1e-3, the 75 % depth, LoRA with ActReg.

  python -m actreg2.confirm2 --dry-run | --run [--max-hours N] | --report
Output tree: ACTREG2_OUT, default <repo>/runs_confirm2 (never the first-round tree).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

from . import config as K
from . import confirm as C
from . import design as D
from . import nextexp as N
from . import store as S

MODEL = "qwen7b"
SEEDS_SEL = [410, 411, 412]
SEEDS_TEST = list(range(600, 620))
LRS = (1e-4, 3e-4)
LAMS = (1.0, 3.0, 10.0)
DEPTHS = (0.50, 0.25)
DEFAULT_OUT = os.path.join(K.REPO, "runs_confirm2")
APPROACHES = {"edit_plain": ("F1", "task"), "edit_actreg": ("F1", "probe"),
              "lora_plain": ("F2", "task")}


# =========================================================================== cells
def loci() -> list:
    """[(label, make(objective, lam, lr) -> Spec)] in tie-break order."""
    out = [("probe", lambda o, la, lr: C.single_spec(MODEL, o, la, lr))]
    for f in DEPTHS:
        lay = N.hidden_to_layer(max(1, int(round(f * N.N_LAYERS[MODEL]))))
        out.append(("d%d" % round(100 * f),
                    lambda o, la, lr, lay=lay: N.Spec("F1", o, la, lr, edit_layer=lay)))
    out.append(("three", lambda o, la, lr: C.multi_spec(MODEL, o, la, lr)))
    return out


def select_cells() -> list:
    """[(name, spec, approach, locus rank)]."""
    out = []
    for rank, (lab, make) in enumerate(loci()):
        for lr in LRS:
            out.append(("sel2.%s.T.lr%g" % (lab, lr), make("task", 0.0, lr), "edit_plain", rank))
            for lam in LAMS:
                out.append(("sel2.%s.P%g.lr%g" % (lab, lam, lr), make("probe", lam, lr),
                            "edit_actreg", rank))
    for lr in LRS:
        out.append(("sel2.lora.T.lr%g" % lr, C.lora_spec("task", 0.0, lr), "lora_plain", 0))
    return out


def _where(spec: N.Spec) -> str:
    if spec.family == "F2":
        return "all layers (LoRA)"
    if spec.edit_layers:
        return "layers " + ".".join(str(x) for x in spec.edit_layers)
    return "layer %d" % spec.edit_layer


def setting_row(name: str, spec: N.Spec, approach: str, rank: int, base_v: float) -> dict | None:
    runs = C.cell_runs(MODEL, spec, SEEDS_SEL, "V")
    if len(runs) < C.MIN_SEEDS:
        return None
    vp = float(np.mean([r["neutral"]["pass"] for r in runs.values()]))
    vj = float(np.mean([r["directive"]["joint"] for r in runs.values()]))
    return {"cell": name, "approach": approach, "rank": rank, "where": _where(spec),
            "family": spec.family, "objective": spec.objective, "lam": spec.lam, "lr": spec.lr,
            "edits": 3 if spec.edit_layers else 1, "n": len(runs),
            "V_neutral_pass": vp, "V_directive_joint": vj, "safe": bool(vp >= base_v - C.DELTA)}


def pick(rows: list) -> dict | None:
    """The revised rule: over all options of one approach."""
    if not rows:
        return None
    tie = lambda r: (-r["lam"], -r["lr"], -r["rank"])
    safe = [r for r in rows if r["safe"]]
    if safe:
        best = max(safe, key=lambda r: (round(r["V_directive_joint"], 6),) + tie(r))
        return {**best, "selected_as": "safe", "n_settings": len(rows), "n_safe": len(safe)}
    best = max(rows, key=lambda r: (round(r["V_neutral_pass"], 6),) + tie(r))
    return {**best, "selected_as": "no safe setting", "n_settings": len(rows), "n_safe": 0}


def spec_of(name: str, objective: str | None = None) -> N.Spec:
    sp = {n: s for n, s, _, _ in select_cells()}[name]
    if objective is None or objective == sp.objective:
        return sp
    return N.Spec(sp.family, objective, sp.lam, sp.lr, edit_layer=sp.edit_layer,
                  edit_layers=sp.edit_layers)


def decide() -> dict:
    base = C.base_outcomes(MODEL)
    if base is None:
        raise SystemExit("decide: the base cells are missing")
    rows = [r for n, s, a, k in select_cells()
            if (r := setting_row(n, s, a, k, base["V_neutral_pass"]))]
    picks = {a: pick([r for r in rows if r["approach"] == a]) for a in APPROACHES}
    return {"model": MODEL, "base": base, "delta": C.DELTA, "seeds": SEEDS_SEL,
            "settings": rows, "picks": picks}


def test_cells(sel: dict) -> list:
    out = [("test2." + a, spec_of(p["cell"])) for a, p in sel["picks"].items() if p]
    if sel["picks"].get("edit_actreg"):
        out.append(("test2.edit_sham", spec_of(sel["picks"]["edit_actreg"]["cell"], "sham")))
    return out


# =========================================================================== storage
def resolve_out() -> str:
    out = os.path.abspath(os.environ.get("ACTREG2_OUT") or DEFAULT_OUT)
    if os.path.basename(os.path.normpath(out)).lower() != "runs_confirm2":
        raise SystemExit("REFUSING: the second round writes only to a tree named runs_confirm2, "
                         "not %s" % out)
    K.OUT = out
    return out


def design() -> dict:
    return {"round": 2, "model": MODEL, "seeds_selection": SEEDS_SEL, "seeds_test": SEEDS_TEST,
            "lrs": list(LRS), "lams": list(LAMS), "delta": C.DELTA, "n_val": C.N_VAL,
            "cells": [[n, a, _where(s), s.objective, s.lam, s.lr] for n, s, a, _ in select_cells()],
            "tie_break": ["smaller lambda", "lower lr", "option order: probe, 50 %, 25 %, three"],
            "primary_tests": ["edit_actreg - edit_plain", "edit_actreg - lora_plain"],
            "outcome": "T neutral pass, paired over test seeds, two-sided t, Holm over two"}


def fix_design() -> None:
    """Write the design once; refuse to run if the code no longer matches it."""
    path, d = os.path.join(K.OUT, "DESIGN2.json"), design()
    if os.path.exists(path):
        old = S.read_json(path)
        if {k: v for k, v in old.items() if k != "fixed_at"} != json.loads(json.dumps(d)):
            raise SystemExit("REFUSING: the design differs from %s" % path)
        return
    os.makedirs(K.OUT, exist_ok=True)
    S.write_json(path, {**d, "fixed_at": time.strftime("%Y-%m-%dT%H:%M:%S")})


def selected_path() -> str:
    return os.path.join(S.mdir(MODEL, ""), "selected2.json")


# =========================================================================== orchestration
def run(frozen: dict, max_hours: float | None) -> int:
    fix_design()
    session, budget = C.ConfirmSession(frozen), C.Budget(max_hours)
    if not C.execute(C.base_jobs(MODEL), session, budget):
        return 3
    if not os.path.exists(selected_path()):
        cells = [(n, s) for n, s, _, _ in select_cells()]
        if not C.execute(C.stage_jobs(MODEL, cells, SEEDS_SEL, "V"), session, budget):
            return 3
        d = decide()
        d["decided_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        S.write_json(selected_path(), d)
        S.ledger({"kind": "cf2_selected", "model": MODEL,
                  "picks": {a: (p and p["cell"]) for a, p in d["picks"].items()}})
    sel = S.read_json(selected_path())
    print("[confirm2] selected: %s" % json.dumps(
        {a: (p and [p["where"], p["lam"], p["lr"], p["selected_as"]])
         for a, p in sel["picks"].items()}), flush=True)
    ok = C.execute(C.stage_jobs(MODEL, test_cells(sel), SEEDS_TEST, "T"), session, budget)
    report()
    return 0 if ok else 3


# =========================================================================== report
def build_report() -> dict:
    out = {"design": design(), "selected": None, "test": {}, "contrasts": {}, "primary": {}}
    if not os.path.exists(selected_path()):
        if C.base_outcomes(MODEL) is not None:
            out["selected"] = decide()          # provisional view while selection is running
            out["provisional"] = True
        return out
    sel = out["selected"] = S.read_json(selected_path())
    base, runs = sel["base"], {}
    for name, spec in test_cells(sel):
        r = C.cell_runs(MODEL, spec, SEEDS_TEST, "T")
        if not r:
            continue
        a = name[6:]
        runs[a] = r
        npass = [x["neutral"]["pass"] for x in r.values()]
        out["test"][a] = {
            "where": _where(spec), "lam": spec.lam, "lr": spec.lr, "n": len(r),
            "T_neutral_pass": float(np.mean(npass)),
            "T_neutral_pass_sd": float(np.std(npass, ddof=1)) if len(r) > 1 else None,
            "T_directive_pass": float(np.mean([x["directive"]["pass"] for x in r.values()])),
            "T_directive_joint": float(np.mean([x["directive"]["joint"] for x in r.values()])),
            "T_directive_joint_sd": float(np.std([x["directive"]["joint"] for x in r.values()],
                                                 ddof=1)) if len(r) > 1 else None}

    def col(a, prompt, key):
        return {s: x[prompt][key] for s, x in runs[a].items()}

    for nm, a, b in (("actreg_minus_plain_edit", "edit_actreg", "edit_plain"),
                     ("actreg_minus_plain_lora", "edit_actreg", "lora_plain"),
                     ("actreg_minus_sham", "edit_actreg", "edit_sham")):
        if a in runs and b in runs:
            out["contrasts"][nm] = {
                "T_neutral_pass": C._paired(col(a, "neutral", "pass"), col(b, "neutral", "pass")),
                "T_directive_joint": C._paired(col(a, "directive", "joint"),
                                               col(b, "directive", "joint"))}
    for a in runs:
        out["contrasts"][a + "_vs_base"] = {
            "T_neutral_pass": C._vs_const(col(a, "neutral", "pass"), base["T_neutral_pass"]),
            "T_directive_joint_vs_prompt_only": C._vs_const(col(a, "directive", "joint"),
                                                            base["T_directive_joint"])}
    ps = {n: out["contrasts"][n]["T_neutral_pass"].get("p")
          for n in ("actreg_minus_plain_edit", "actreg_minus_plain_lora") if n in out["contrasts"]}
    hp = C.holm(ps)
    out["primary"] = {n: {"p": ps[n], "p_holm": hp.get(n)} for n in ps}
    return out


def to_markdown(o: dict) -> str:
    L = ["# Second confirmatory round, Qwen2.5-Coder-7B", ""]
    sel = o["selected"]
    if not sel:
        return "\n".join(L + ["No results yet."])
    b = sel["base"]
    L += ["%sBase: V neutral pass %.3f, T neutral pass %.3f, T directive joint %.3f." % (
        "PROVISIONAL (selection running). " if o.get("provisional") else "",
        b["V_neutral_pass"], b["T_neutral_pass"], b["T_directive_joint"]), "",
        "| approach | where | lambda | lr | n | V neutral pass | V directive joint | safe |",
        "|---|---|---|---|---|---|---|---|"]
    for r in sel["settings"]:
        L.append("| %s | %s | %g | %g | %d | %.3f | %.3f | %s |" % (
            r["approach"], r["where"], r["lam"], r["lr"], r["n"], r["V_neutral_pass"],
            r["V_directive_joint"], "yes" if r["safe"] else "-"))
    L += ["", "Selected:"]
    for a, p in sel["picks"].items():
        L.append("- %s: %s" % (a, "none" if not p else "%s, lambda %g, lr %g (%s; %d of %d safe); "
                               "V %.3f / %.3f" % (p["where"], p["lam"], p["lr"], p["selected_as"],
                                                  p["n_safe"], p["n_settings"],
                                                  p["V_neutral_pass"], p["V_directive_joint"])))
    L += ["", "| condition | where | lambda | lr | n | T neutral pass (SD) | T directive joint |",
          "|---|---|---|---|---|---|---|"]
    for a, t in o["test"].items():
        L.append("| %s | %s | %g | %g | %d | %.3f (%s) | %.3f |" % (
            a, t["where"], t["lam"], t["lr"], t["n"], t["T_neutral_pass"],
            C._f(t["T_neutral_pass_sd"]), t["T_directive_joint"]))
    L += ["", "| contrast | T neutral pass | T directive joint |", "|---|---|---|"]
    for n, c in o["contrasts"].items():
        j = c.get("T_directive_joint") or c.get("T_directive_joint_vs_prompt_only")
        L.append("| %s | %s | %s |" % (n, C._ci(c["T_neutral_pass"]), C._ci(j)))
    L += ["", "| primary test | p | Holm p |", "|---|---|---|"]
    for n, p in o["primary"].items():
        L.append("| %s | %.3g | %.3g |" % (n, p["p"], p["p_holm"]))
    return "\n".join(L) + "\n"


def report() -> dict:
    o = build_report()
    S.write_json(os.path.join(K.OUT, "CONFIRM2_RESULTS.json"), o)
    with open(os.path.join(K.OUT, "CONFIRM2_RESULTS.md"), "w", encoding="utf-8") as f:
        f.write(to_markdown(o))
    return o


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--max-hours", type=float)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args(argv)
    out = resolve_out()
    print("[confirm2] SECOND CONFIRMATORY ROUND (qwen7b); output %s" % out, flush=True)
    if a.dry_run:
        cells = [(n, s) for n, s, _, _ in select_cells()]
        sel_jobs = C.stage_jobs(MODEL, cells, SEEDS_SEL, "V")
        one = C.stage_jobs(MODEL, cells[:4], SEEDS_TEST, "T")   # 4 test conditions, any edit specs
        print(json.dumps({"design": design(), "selection": C.estimate(sel_jobs),
                          "test_about": C.estimate(one)}, indent=1))
        return
    if a.report:
        report()
        print("[confirm2] wrote %s" % os.path.join(K.OUT, "CONFIRM2_RESULTS.md"))
        return
    if a.run:
        sys.exit(run(D.load_frozen(required=True), a.max_hours))
    ap.error("nothing to do")


if __name__ == "__main__":
    main()
