"""Generate the result tables of Section 7 from the confirmatory replication report.

Reads CONFIRM_RESULTS.json (written by `python -m actreg2.confirm --report`) and writes one
LaTeX table per file to paper/manuscript/sections/gen/. A model whose results are not in the
report yet gets red [P] cells, so the script can be rerun as models finish.

Usage: python fill_confirm.py [path/to/CONFIRM_RESULTS.json]
"""
from __future__ import annotations

import json
import os
import statistics as st
import sys

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "runs_confirm", "CONFIRM_RESULTS.json")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "paper", "manuscript", "sections", "gen")
MODELS = [("qwen3b", "Qwen-3B"), ("sc2_3b", "StarCoder2-3B"),
          ("granite3b", "Granite-3B"), ("qwen7b", "Qwen-7B")]
APPROACHES = [("edit_plain", "Small edit, plain"), ("edit_actreg", r"Small edit, regularized"),
              ("lora_plain", "LoRA, plain"), ("lora_actreg", r"LoRA, regularized")]
TEST_ROWS = [("edit_plain", "Small edit, plain"), ("edit_actreg", r"Small edit, regularized"),
             ("edit_sham", "Small edit, sham"), ("lora_plain", "LoRA, plain"),
             ("lora_actreg", r"LoRA, regularized"),
             ("edit_transferred", r"Small edit, regularized, transferred")]
P = r"\PCELL"
# Collapsed runs: rel50 = T neutral pass below half the base model's T neutral pass (the definition
# of the text); the design fixed abs30 (< COLLAPSE_ABS), stored as n_collapsed in the report and
# shown in parentheses where it differs. COLLAPSE_DEF = "abs30" restores the registered column.
COLLAPSE_DEF = "rel50"
COLLAPSE_ABS = 0.30
EPS = 1e-9


def collapsed_cell(t: dict, base_t: float) -> str:
    """Collapsed-run count of a test condition: rel50 count, registered abs30 count beside."""
    if COLLAPSE_DEF == "abs30":
        return "%d" % t["n_collapsed"]
    rel = sum(v < 0.5 * base_t - EPS for v in t["runs"]["neutral_pass"].values())
    return "%d" % rel if rel == t["n_collapsed"] else "%d (%d)" % (rel, t["n_collapsed"])


def f2(x: float) -> str:
    return "%.2f" % x


def lr_tex(lr: float) -> str:
    return {1e-4: r"$10^{-4}$", 3e-4: r"$3{\times}10^{-4}$", 1e-3: r"$10^{-3}$"}[lr]


def p_tex(p: float) -> str:
    if p >= 0.001:
        return "%.3f" % p
    mant, exp = ("%.1e" % p).split("e")
    return r"$%s{\times}10^{%d}$" % (mant, int(exp))


def ci(c: dict | None, signed: bool = True) -> str:
    if not c or c.get("mean") is None:
        return P
    return "$%+.2f$ [$%+.2f$, $%+.2f$]" % (c["mean"], c["lo"], c["hi"])


def table_select(R: dict) -> str:
    L = []
    for i, (m, name) in enumerate(MODELS):
        r = R["models"].get(m)
        for j, (a, label) in enumerate(APPROACHES):
            head = name if j == 0 else ("(%s)" % (f2(r["selected"]["base"]["V_neutral_pass"])
                                                  if r else P) if j == 1 else "")
            lora = a.startswith("lora")
            pk = r["selected"]["picks"].get(a) if r else None
            if pk is None:
                cells = ["--" if lora else P, "--" if a.endswith("plain") else P, P, P, P, P]
            else:
                dag = "" if pk["selected_as"] == "safe" else r"$^\dagger$"
                cells = ["--" if lora else str(pk["edits"]),
                         "--" if a.endswith("plain") else "%g" % pk["lam"], lr_tex(pk["lr"]),
                         f2(pk["V_neutral_pass"]) + dag, f2(pk["V_directive_joint"]),
                         "%d/%d" % (pk["n_safe"], pk["n_settings"])]
            L.append("%s & %s & %s \\\\" % (head, label, " & ".join(cells)))
        L.append(r"\midrule" if i < len(MODELS) - 1 else r"\bottomrule")
    return "\n".join(L)


def table_test(R: dict) -> str:
    L = []
    for i, (m, name) in enumerate(MODELS):
        r = R["models"].get(m)
        b = r["selected"]["base"] if r else None
        L.append("%s & Base model / prompt alone & -- & %s & -- & %s \\\\" % (
            name, f2(b["T_neutral_pass"]) if b else P, f2(b["T_directive_joint"]) if b else P))
        for a, label in TEST_ROWS:
            if a == "edit_transferred" and m == "qwen3b":
                continue
            t = r["test"].get(a) if r else None
            if t is None and r and a == "edit_transferred":
                continue  # the rule selected the transferred setting itself on this model
            if t is None:
                L.append(" & %s & %s & %s & %s & %s \\\\" % (label, P, P, P, P))
                continue
            dj = list(t["runs"]["directive_joint"].values())
            L.append(" & %s & %d & %s (%s) & %s & %s (%s) \\\\" % (
                label, t["n"], f2(t["T_neutral_pass"]), f2(t["T_neutral_pass_sd"]),
                collapsed_cell(t, b["T_neutral_pass"]), f2(t["T_directive_joint"]), f2(st.stdev(dj))))
        L.append(r"\midrule" if i < len(MODELS) - 1 else r"\bottomrule")
    return "\n".join(L)


def table_primary(R: dict) -> str:
    L = []
    for m, name in MODELS:
        r = R["models"].get(m)
        for k, (tag, key) in enumerate((("(a)", "actreg_minus_plain_edit"),
                                        ("(b)", "actreg_minus_plain_lora"))):
            c = r["contrasts"].get(key, {}).get("T_neutral_pass") if r else None
            pr = R["primary"].get("%s.%s" % (m, key), {})
            head = name if k == 0 else ""
            if not c or c.get("mean") is None:
                L.append("%s & %s & %s & %s & %s & %s & %s \\\\" % (head, tag, P, P, P, P, P))
                continue
            L.append("%s & %s & %d & $%+.2f$ & [$%+.2f$, $%+.2f$] & %s & %s \\\\" % (
                head, tag, c["n"], c["mean"], c["lo"], c["hi"], p_tex(pr["p"]),
                p_tex(pr["p_holm"])))
    return "\n".join(L) + "\n\\bottomrule"


def table_secondary(R: dict) -> str:
    def row(label, fn, skip_first=False):
        cells = []
        for m, _ in MODELS:
            r = R["models"].get(m)
            cells.append("--" if (skip_first and m == "qwen3b") else (fn(r) if r else P))
        return "%s & %s \\\\" % (label, " & ".join(cells))

    def vs_base(a, key):
        return lambda r: ci(r["contrasts"].get("%s_vs_base" % a, {}).get(key))

    def between(name, key="T_neutral_pass"):
        # a contrast absent on a finished model does not exist there (own = transferred)
        return lambda r: ci(r["contrasts"][name].get(key)) if name in r["contrasts"] else "--"

    L = [r"\multicolumn{5}{l}{\emph{Neutral pass, selected setting minus base model "
         r"(non-inferiority, margin 0.05)}} \\"]
    L += [row(lab, vs_base(a, "T_neutral_pass")) for a, lab in APPROACHES]
    L += [r"\midrule", r"\multicolumn{5}{l}{\emph{Directive joint-win, selected setting minus "
          r"directive prompt alone}} \\"]
    L += [row(lab, vs_base(a, "T_directive_joint_vs_prompt_only")) for a, lab in APPROACHES]
    L += [r"\midrule", r"\multicolumn{5}{l}{\emph{Neutral pass, between conditions}} \\",
          row(r"Small edit, regularized minus sham", between("actreg_minus_sham")),
          row(r"Small edit, regularized: own minus transferred", between("own_minus_transferred"),
              skip_first=True),
          row(r"LoRA, regularized minus LoRA, plain", between("lora_actreg_minus_lora_plain")),
          r"\midrule", r"\multicolumn{5}{l}{\emph{Directive joint-win, between conditions}} \\",
          row(r"Small edit, regularized minus sham",
              between("actreg_minus_sham", "T_directive_joint")),
          row(r"Small edit, regularized: own minus transferred",
              between("own_minus_transferred", "T_directive_joint"), skip_first=True),
          r"\bottomrule"]
    return "\n".join(L)


LAYER_ROWS = {"qwen3b": [("probe layer", 25), (r"25\% of the depth", 8),
                         (r"50\% of the depth", 17), (r"75\% of the depth", 26)],
              "sc2_3b": [("probe layer", 25), (r"25\% of the depth", 7),
                         (r"50\% of the depth", 14), (r"75\% of the depth", 21)],
              "granite3b": [("probe layer", 15), (r"25\% of the depth", 7),
                            (r"75\% of the depth", 23)],
              "qwen7b": [("probe layer", 25), (r"25\% of the depth", 6),
                         (r"50\% of the depth", 13), (r"75\% of the depth", 20)]}
PROBE = {"qwen3b": 25, "sc2_3b": 25, "granite3b": 15, "qwen7b": 25}


def table_layer(R: dict) -> str:
    L = []
    for i, (m, name) in enumerate(MODELS):
        r = R["models"].get(m)
        got = {x["decoder_layer"]: x for x in r["layer_check"]} if r else {}
        for j, (label, lay) in enumerate(LAYER_ROWS[m]):
            x = got.get(lay)

            def cell(v):
                return "%s / %s" % (P + "{}", P) if not v else "%s / %s" % (
                    f2(v["V_neutral_pass"]), f2(v["V_directive_joint"]))
            act = "n/a" if lay > PROBE[m] else cell(x and x["actreg"])
            L.append("%s & %s & %d & %s & %s \\\\" % (name if j == 0 else "", label, lay,
                                                     cell(x and x["plain"]), act))
        L.append(r"\midrule" if i < len(MODELS) - 1 else r"\bottomrule")
    return "\n".join(L)


MECH_ROWS = [("edit_plain", "Small edit, plain"), ("edit_actreg", r"Small edit, regularized"),
             ("edit_sham", "Small edit, sham")]


def _locus(model: str, spec: dict) -> str:
    multi = {"qwen3b": "L15.20.25", "sc2_3b": "L15.21.25", "granite3b": "L5.10.15",
             "qwen7b": "L13.19.25"}
    return multi[model] if spec["edits"] == 3 else "L%d" % PROBE[model]


def mechanism(model: str, spec: dict, root: str) -> dict | None:
    """Over the 20 test runs of one condition: median task loss at step 0 and over the last
    three traced steps (140, 160, 180), and the share of (task, run) pairs whose
    neutral-prompt output on T equals the base model's output."""
    gate = "nogate" if spec["objective"] == "task" else "sel"
    stem = "nx__%s__F1@%s__syn__%s__%s__lam%g__lr%g" % (
        model, _locus(model, spec), spec["objective"], gate, spec["lam"], spec["lr"])
    with open(os.path.join(root, model, "cells", "cfA__base-%s__neutral.json" % model),
              encoding="utf-8") as f:
        base = [r["gen"].strip() for r in json.load(f)["recs"][30:]]
    start, end, same = [], [], []
    for seed in range(500, 520):
        side = os.path.join(root, model, "adapters", "%s__s%d.json" % (stem, seed))
        cell = os.path.join(root, model, "cells", "cfT__%s__s%d__neutral.json" % (stem, seed))
        if not (os.path.exists(side) and os.path.exists(cell)):
            continue
        with open(side, encoding="utf-8") as f:
            tr = json.load(f)["diag"]["loss_trace_every20"]
        start.append(tr[0])
        end.append(st.mean(tr[-3:]))
        with open(cell, encoding="utf-8") as f:
            gens = [r["gen"].strip() for r in json.load(f)["recs"]]
        same.append(sum(a == b for a, b in zip(gens, base)) / len(base))
    if not start:
        return None
    return {"n": len(start), "start": st.median(start), "end": st.median(end),
            "same": st.mean(same)}


def table_mechanism(R: dict, root: str) -> str:
    L = []
    for i, (m, name) in enumerate(MODELS):
        r = R["models"].get(m)
        for j, (a, label) in enumerate(MECH_ROWS):
            t = r["test"].get(a) if r else None
            mech = mechanism(m, t["spec"], root) if t else None
            if mech is None:
                L.append("%s & %s & %s & %s & %s & %s & %s \\\\" % (name if j == 0 else "",
                                                                   label, P, P, P, P, P))
                continue
            L.append("%s & %s & %.3f & %.3f & %d\\%% & %s & %s \\\\" % (
                name if j == 0 else "", label, mech["start"], mech["end"],
                round(100 * mech["same"]), f2(t["T_neutral_pass"]), f2(t["T_directive_joint"])))
        L.append(r"\midrule" if i < len(MODELS) - 1 else r"\bottomrule")
    return "\n".join(L)


SUPP_ROWS = [("sc2_3b", [("edit_transferred", r"Small edit, regularized, transferred", False),
                         ("supp.edit_transferred_sham", r"Small edit, sham, same setting", True)]),
             ("qwen7b", [("edit_plain", r"Three edits, plain", False),
                         ("supp.edit3_actreg", r"Three edits, regularized", True),
                         ("supp.edit3_sham", r"Three edits, sham", True),
                         ("lora_plain", r"LoRA, plain", False)])]


def table_supplement(R: dict) -> str:
    """Conditions added after the first results (marked) next to the ones they are compared with."""
    names, L = dict(MODELS), []
    for i, (m, rows) in enumerate(SUPP_ROWS):
        r, head = R["models"][m], names[m]
        for a, label, added in rows:
            t = r["test"].get(a)
            if t is None:
                L.append("%s & %s & %s & %s & %s & %s \\\\" % (head, label, P, P, P, P))
            else:
                dj = list(t["runs"]["directive_joint"].values())
                sp = t["spec"]
                L.append("%s & %s%s & %s, %s & %d & %s (%s) & %s (%s) \\\\" % (
                    head, label, r"$^{*}$" if added else "",
                    "--" if not sp["lam"] else "%g" % sp["lam"], lr_tex(sp["lr"]), t["n"],
                    f2(t["T_neutral_pass"]), f2(t["T_neutral_pass_sd"]),
                    f2(t["T_directive_joint"]), f2(st.stdev(dj))))
            head = ""
        L.append(r"\midrule" if i < len(SUPP_ROWS) - 1 else r"\bottomrule")
    return "\n".join(L)


def main() -> None:
    src = sys.argv[1] if len(sys.argv) > 1 else SRC
    with open(src, encoding="utf-8") as f:
        R = json.load(f)
    os.makedirs(OUT, exist_ok=True)
    for name, fn in (("confirm_select", table_select), ("confirm_test", table_test),
                     ("confirm_primary", table_primary), ("confirm_secondary", table_secondary),
                     ("confirm_layer", table_layer), ("confirm_supplement", table_supplement)):
        with open(os.path.join(OUT, name + ".tex"), "w", encoding="utf-8") as f:
            f.write(fn(R) + "\n")      # no leading comment: the body may start with \multicolumn
    with open(os.path.join(OUT, "confirm_mechanism.tex"), "w", encoding="utf-8") as f:
        f.write(table_mechanism(R, os.path.dirname(os.path.abspath(src))) + "\n")
    print("wrote 6 table bodies for", list(R["models"]))


if __name__ == "__main__":
    main()
