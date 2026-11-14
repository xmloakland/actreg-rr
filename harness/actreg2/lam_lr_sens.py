"""Learning rate against regularization strength in the replication's selection grid (post hoc,
descriptive; written 2026-11-13 for the revision that limits configuration to these two).

    python -m actreg2.lam_lr_sens      -> runs_gap/lamlr/lam_lr_sens.json and .md

Reads runs_confirm/CONFIRM_RESULTS.json (read only). For every regularized approach (alignment term,
not the sham) on every model and every number of edits with a full 3 x 3 grid (lr {1e-4, 3e-4, 1e-3}
x lambda {1, 3, 10}, 3 runs per setting, 30 validation tasks V), and for each outcome (V neutral
pass, V directive joint-win):
    range_lr   mean over lambda of (max - min over lr)
    range_lam  mean over lr of (max - min over lambda)
    eta2_lr, eta2_lam  shares of the between-setting sum of squares of the two main effects
                       (balanced 3 x 3 grid of setting means; the rest is their interaction)
and the number of safe settings per lr and per lambda.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

from . import config as K

SRC = os.path.join(K.REPO, "runs_confirm", "CONFIRM_RESULTS.json")
OUT = os.path.join(K.REPO, "runs_gap", "lamlr")
LRS, LAMS = (1e-4, 3e-4, 1e-3), (1.0, 3.0, 10.0)
OUTCOMES = ("V_neutral_pass", "V_directive_joint")
NAMES = {"F1": "edit", "F2": "LoRA"}


def grid(settings: list, family: str, edits: int, field: str) -> np.ndarray | None:
    g = np.full((len(LRS), len(LAMS)), np.nan)
    for s in settings:
        if s["family"] == family and s["edits"] == edits and s["objective"] == "probe":
            if s["lr"] in LRS and s["lam"] in LAMS:
                g[LRS.index(s["lr"]), LAMS.index(s["lam"])] = s[field]
    return None if np.isnan(g).any() else g


def decompose(g: np.ndarray) -> dict:
    m = g.mean()
    ss_lr = len(LAMS) * ((g.mean(axis=1) - m) ** 2).sum()
    ss_lam = len(LRS) * ((g.mean(axis=0) - m) ** 2).sum()
    ss = ((g - m) ** 2).sum()
    return {"range_lr": float((g.max(axis=0) - g.min(axis=0)).mean()),
            "range_lam": float((g.max(axis=1) - g.min(axis=1)).mean()),
            "eta2_lr": float(ss_lr / ss) if ss else None, "eta2_lam": float(ss_lam / ss) if ss else None}


def main() -> int:
    with open(SRC, encoding="utf-8") as f:
        d = json.load(f)
    rows = []
    for model, x in d["models"].items():
        settings = x["selected"]["settings"]
        for family in ("F1", "F2"):
            for edits in (1, 3):
                gs = {o: grid(settings, family, edits, o) for o in OUTCOMES}
                if any(g is None for g in gs.values()):
                    continue
                safe = np.zeros((3, 3), int)
                for s in settings:
                    if s["family"] == family and s["edits"] == edits and s["objective"] == "probe" \
                            and s["lr"] in LRS and s["lam"] in LAMS:
                        safe[LRS.index(s["lr"]), LAMS.index(s["lam"])] = int(bool(s["safe"]))
                rows.append({"model": model, "approach": "%s%s, regularized" % (NAMES[family], "" if edits == 1 else " x3"),
                             "family": family, "edits": edits,
                             **{o: {"grid": gs[o].round(3).tolist(), **decompose(gs[o])} for o in OUTCOMES},
                             "safe_by_lr": safe.sum(axis=1).tolist(), "safe_by_lam": safe.sum(axis=0).tolist()})
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "lam_lr_sens.json"), "w", encoding="utf-8") as f:
        json.dump({"source": SRC, "lrs": LRS, "lams": LAMS, "rows": rows}, f, indent=1)
    L = ["# Learning rate against regularization strength (replication selection grid, V, post hoc)", "",
         "| model | approach | pass: range lr | range lambda | eta2 lr | eta2 lambda | joint: range lr | range lambda | "
         "eta2 lr | eta2 lambda | safe by lr (1e-4,3e-4,1e-3) | safe by lambda (1,3,10) |", "|" + "---|" * 12]
    for r in rows:
        p, j = r["V_neutral_pass"], r["V_directive_joint"]
        L.append("| %s | %s | %.3f | %.3f | %.2f | %.2f | %.3f | %.3f | %.2f | %.2f | %s | %s |" % (
            r["model"], r["approach"], p["range_lr"], p["range_lam"], p["eta2_lr"], p["eta2_lam"],
            j["range_lr"], j["range_lam"], j["eta2_lr"], j["eta2_lam"], r["safe_by_lr"], r["safe_by_lam"]))
    with open(os.path.join(OUT, "lam_lr_sens.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
