"""Generate the tables of the second round on Qwen-7B (Section 7) from its report.

Reads CONFIRM2_RESULTS.json (written by `python -m actreg2.confirm2 --report`) and the
per-run result files next to it, and writes two LaTeX table bodies to
paper/manuscript/sections/gen/: confirm2_test.tex (selected settings, validation and test
outcomes) and confirm2_contrasts.tex (primary tests and secondary contrasts).

Usage: python fill_confirm2.py [path/to/CONFIRM2_RESULTS.json]
"""
from __future__ import annotations

import glob
import json
import os
import sys

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "runs_confirm2", "CONFIRM2_RESULTS.json")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "paper", "manuscript", "sections", "gen")
ROWS = [("edit_plain", "Small edit, plain"), ("edit_actreg", r"Small edit, regularized"),
        ("edit_sham", "Small edit, sham"), ("lora_plain", "LoRA, plain")]
CONTRASTS = [("actreg_minus_plain_edit", r"(a) Regularized $-$ plain small edit", True),
             ("actreg_minus_plain_lora", r"(b) Regularized $-$ plain LoRA", True),
             ("actreg_minus_sham", r"Regularized $-$ sham", False),
             ("edit_plain_vs_base", r"Plain small edit $-$ base / prompt", False),
             ("edit_actreg_vs_base", r"Regularized $-$ base / prompt", False),
             ("lora_plain_vs_base", r"Plain LoRA $-$ base / prompt", False),
             ("edit_sham_vs_base", r"Sham $-$ base / prompt", False)]
COLLAPSE = 0.30      # abs30, the absolute line of the first rounds
COLLAPSE_REL = 0.5   # rel50: below half the base model's T neutral pass (the definition of the text)
COLLAPSE_DEF = "rel50"
EPS = 1e-9


def f2(x: float) -> str:
    return "%.2f" % x


def lr_tex(lr: float) -> str:
    return {1e-4: r"$10^{-4}$", 3e-4: r"$3{\times}10^{-4}$"}[lr]


def p_tex(p: float) -> str:
    if p >= 0.001:
        return "%.3f" % p
    mant, exp = ("%.1e" % p).split("e")
    return r"$%s{\times}10^{%d}$" % (mant, int(exp))


def ci(c: dict) -> str:
    return "$%+.2f$ [$%+.2f$, $%+.2f$]" % (c["mean"], c["lo"], c["hi"])


def where_tex(where: str) -> str:
    if where.startswith("layers"):
        return "layers " + ", ".join(where.split()[1].split("."))
    return where


def collapsed(cells: str, cell: str, base_t: float) -> tuple[int, int]:
    """Runs of a test condition whose neutral pass rate on T is below the collapse line
    (COLLAPSE_DEF: rel50 = COLLAPSE_REL x the base model's T neutral pass, abs30 = COLLAPSE)."""
    line = COLLAPSE if COLLAPSE_DEF == "abs30" else COLLAPSE_REL * base_t - EPS
    vals = []
    for p in glob.glob(os.path.join(cells, "cfT*__neutral.json")):
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        if d["meta"]["job"]["cell"] == cell:
            vals.append(d["summary"]["pass"])
    return sum(v < line for v in vals), len(vals)


def table_test(R: dict, cells: str) -> str:
    base = R["selected"]["base"]
    picks = R["selected"]["picks"]
    L = [r"Base model / prompt alone & -- & -- & -- & %s / %s & %s & -- & %s \\"
         % (f2(base["V_neutral_pass"]), f2(base["V_directive_joint"]),
            f2(base["T_neutral_pass"]), f2(base["T_directive_joint"]))]
    for a, label in ROWS:
        t = R["test"][a]
        pk = picks.get("edit_actreg" if a == "edit_sham" else a)
        sel = "--" if a == "edit_sham" else "%s / %s" % (f2(pk["V_neutral_pass"]),
                                                         f2(pk["V_directive_joint"]))
        lam = "--" if t["lam"] == 0 else "%g" % t["lam"]
        n_c, n = collapsed(cells, "test2." + a, base["T_neutral_pass"])
        L.append(r"%s & %s & %s & %s & %s & %s (%s) & %d/%d & %s (%s) \\"
                 % (label, where_tex(t["where"]), lam, lr_tex(t["lr"]), sel,
                    f2(t["T_neutral_pass"]), f2(t["T_neutral_pass_sd"]), n_c, n,
                    f2(t["T_directive_joint"]), f2(t["T_directive_joint_sd"])))
    return "\n".join(L) + "\n"


def table_contrasts(R: dict) -> str:
    holm = {k: v for k, v in R["primary"].items()} if isinstance(R["primary"], dict) else {}
    L = []
    for key, label, primary in CONTRASTS:
        c = R["contrasts"][key]
        dj = c.get("T_directive_joint") or c.get("T_directive_joint_vs_prompt_only")
        if primary:
            h = holm[key]
            ptxt = r"%s (Holm %s)" % (p_tex(h["p"]), p_tex(h["p_holm"]))
        else:
            ptxt = p_tex(c["T_neutral_pass"]["p"])
        L.append(r"%s & %s & %s & %s \\" % (label, ci(c["T_neutral_pass"]), ptxt, ci(dj)))
        if key == "actreg_minus_plain_lora":
            L.append(r"\midrule")
    return "\n".join(L) + "\n"


def main() -> None:
    src = sys.argv[1] if len(sys.argv) > 1 else SRC
    with open(src, encoding="utf-8") as f:
        R = json.load(f)
    cells = os.path.join(os.path.dirname(src), R["selected"]["model"], "cells")
    os.makedirs(OUT, exist_ok=True)
    for name, body in (("confirm2_test", table_test(R, cells)),
                       ("confirm2_contrasts", table_contrasts(R))):
        with open(os.path.join(OUT, name + ".tex"), "w", encoding="utf-8") as f:
            f.write(body)
        print("wrote", name)


if __name__ == "__main__":
    main()
