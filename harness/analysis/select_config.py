"""Validation/test re-analysis of the stored benchmark cells (CPU only, read-only).

The 66 benchmark tasks are split by provenance: the 30 tasks inherited from the earlier
study form the validation set V, the 36 tasks authored for this study form the test set T.
For every stored (model, approach, layers, lambda, lr) cell the script reports the mean over
training runs of neutral-prompt pass and directive-prompt joint-win on V and on T, applies
the selection rule on V only, and prints what the selected setting scores on T.

Usage: python select_config.py [--json out.json]
"""
from __future__ import annotations

import collections
import glob
import json
import math
import os
import re
import statistics as st
import sys

from scipy import stats

MAIN = r"<root>/actreg_rr/runs"
NEXT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "runs_next")
MODELS = ["qwen3b", "sc2_3b", "granite3b", "qwen7b"]
PROBE = {"qwen3b": "L25", "qwen7b": "L25", "sc2_3b": "L25", "granite3b": "L15"}
N_VAL = 30          # first 30 tasks of the frozen benchmark = the earlier study's tasks
DELTA = 0.05        # safety margin on validation neutral pass

RE_BASE = re.compile(r"(?:nx)?bench__base(?:-\w+)?__(neutral|directive)$")
RE_MAIN = re.compile(
    r"bench__(\w+?)__(F\d)__(\w+)__(\w+)__lam([\d.]+)__lr([\d.]+)__s(\d+)__(\w+)$")
RE_NEXT = re.compile(
    r"nxbench__nx__(\w+?)__(F\d@[\w.\-]+)__(\w+)__(\w+)__(\w+)__lam([\d.]+)__lr([\d.]+)"
    r"__s(\d+)__(\w+)$")


def split(recs: list) -> tuple:
    """Per-cell outcome on the validation tasks and on the test tasks."""
    def agg(rs: list) -> dict:
        return {"pass": st.mean(float(r["test_pass"]) for r in rs),
                "joint": st.mean(float(r["joint"]) for r in rs)}
    return agg(recs[:N_VAL]), agg(recs[N_VAL:])


def load() -> tuple:
    """cells[(model, fam, obj, gate, lam, lr)][seed][prompt] = (V, T); base[model][prompt]."""
    cells: dict = collections.defaultdict(lambda: collections.defaultdict(dict))
    base: dict = collections.defaultdict(dict)
    order = None
    for m in MODELS:
        for root, pat in ((MAIN, "bench__*"), (NEXT, "nxbench__*")):
            for f in glob.glob(os.path.join(root, m, "cells", pat + ".json")):
                name = os.path.basename(f)[:-5]
                with open(f, encoding="utf-8") as fh:
                    d = json.load(fh)
                ids = [r["id"] for r in d["recs"]]
                if len(ids) != 66:
                    continue
                order = order or ids
                assert ids == order, name
                vt = split(d["recs"])
                mb = RE_BASE.match(name)
                if mb:
                    base[m][mb.group(1)] = vt
                    continue
                mm = RE_MAIN.match(name)
                if mm:
                    _, fam, obj, gate, lam, lr, seed, pr = mm.groups()
                    fam = {"F1": "edit@probe", "F2": "lora@all", "F3": "edit64@probe"}[fam]
                else:
                    mm = RE_NEXT.match(name)
                    if not mm:
                        continue
                    _, famtag, corpus, obj, gate, lam, lr, seed, pr = mm.groups()
                    if corpus != "syn":
                        continue
                    f_, loc = famtag.split("@")
                    if f_ == "F1":
                        fam = "edit@probe" if loc == PROBE[m] else "edit@" + loc
                    else:
                        fam = "lora@" + loc
                cells[(m, fam, obj, gate, float(lam), float(lr))][int(seed)][pr] = vt
    return cells, base


def mean_ci(x: list) -> tuple:
    n = len(x)
    m = st.mean(x)
    if n < 2:
        return m, float("nan"), float("nan")
    h = stats.t.ppf(.975, n - 1) * st.stdev(x) / math.sqrt(n)
    return m, m - h, m + h


def summarize(cell: dict) -> dict:
    out = {"n": len(cell)}
    for part, idx in (("V", 0), ("T", 1)):
        for pr, metric in (("neutral", "pass"), ("directive", "joint")):
            xs = {s: v[pr][idx][metric] for s, v in cell.items() if pr in v}
            out[f"{part}_{pr}"] = st.mean(xs.values()) if xs else float("nan")
            out[f"{part}_{pr}_xs"] = xs
    return out


GROUPS = {
    "edit plain": lambda k: k[1] == "edit@probe" and k[2] == "task",
    "edit + ActReg": lambda k: k[1] == "edit@probe" and k[2] == "probe",
    "LoRA plain": lambda k: k[1] == "lora@all" and k[2] == "task",
    "LoRA + ActReg": lambda k: k[1] == "lora@all" and k[2] == "probe",
    "3 edits plain": lambda k: "." in k[1] and k[2] == "task",
    "3 edits + ActReg": lambda k: "." in k[1] and k[2] == "probe",
}
PAIRS = (("edit + ActReg", "edit plain"), ("LoRA + ActReg", "LoRA plain"),
         ("3 edits + ActReg", "3 edits plain"), ("3 edits plain", "edit plain"),
         ("edit + ActReg", "LoRA plain"))


def main() -> None:
    cells, base = load()
    res: dict = {}
    for m in MODELS:
        bV, bT = base[m]["neutral"][0]["pass"], base[m]["neutral"][1]["pass"]
        jV, jT = base[m]["directive"][0]["joint"], base[m]["directive"][1]["joint"]
        print(f"\n===== {m}: base neutral pass V {bV:.3f} T {bT:.3f} | "
              f"base directive joint V {jV:.3f} T {jT:.3f}")
        rows = []
        for key, cell in sorted(cells.items()):
            if key[0] != m or key[3] == "sat" or key[2] == "sham":
                continue
            s = summarize(cell)
            s["key"] = key
            s["safe"] = s["V_neutral"] >= bV - DELTA
            rows.append(s)
            print(f"  {key[1]:16s} {key[2]:5s} lam{key[4]:<4g} lr{key[5]:<7g} n={s['n']:2d} | "
                  f"V pass {s['V_neutral']:.3f} joint {s['V_directive']:.3f} | "
                  f"T pass {s['T_neutral']:.3f} joint {s['T_directive']:.3f} | "
                  f"{'safe' if s['safe'] else '-'}")
        res[m] = {"base": {"V_pass": bV, "T_pass": bT, "V_joint": jV, "T_joint": jT},
                  "pick": {}}
        for g, pred in GROUPS.items():
            cand = [r for r in rows if pred(r["key"])]
            if not cand:
                continue
            safe = [r for r in cand if r["safe"]]
            if safe:
                pick = max(safe, key=lambda r: (round(r["V_directive"], 6),
                                                -r["key"][4], -r["key"][5]))
                tag = "safe"
            else:
                pick = max(cand, key=lambda r: (round(r["V_neutral"], 6),
                                                -r["key"][4], -r["key"][5]))
                tag = "NO SAFE SETTING (max V pass)"
            k = pick["key"]
            print(f"  -> {g:17s}: lam {k[4]:g} lr {k[5]:g} [{tag}; {len(cand)} settings, "
                  f"{len(safe)} safe] T pass {pick['T_neutral']:.3f} (base {bT:.3f})  "
                  f"T joint {pick['T_directive']:.3f} (base {jT:.3f})  n={pick['n']}")
            res[m]["pick"][g] = {"lam": k[4], "lr": k[5], "safe": bool(safe),
                                 "n_settings": len(cand), "n_safe": len(safe),
                                 **{kk: vv for kk, vv in pick.items() if kk != "key"}}
    print("\n===== contrasts on T between selected settings")
    for m in MODELS:
        p = res[m]["pick"]
        for a, b_ in PAIRS:
            if a not in p or b_ not in p:
                continue
            for metric in ("T_neutral", "T_directive"):
                xa, xb = p[a][metric + "_xs"], p[b_][metric + "_xs"]
                common = sorted(set(xa) & set(xb))
                if len(common) >= 3:
                    d = [xa[s] - xb[s] for s in common]
                    mm_, lo, hi = mean_ci(d)
                    print(f"  {m:10s} {a} - {b_} {metric}: {mm_:+.3f} [{lo:+.3f}, {hi:+.3f}] "
                          f"n={len(d)} paired, positive in {sum(v > 0 for v in d)}")
                else:
                    A, B = list(xa.values()), list(xb.values())
                    va, vb = st.variance(A) / len(A), st.variance(B) / len(B)
                    df = (va + vb) ** 2 / (va ** 2 / (len(A) - 1) + vb ** 2 / (len(B) - 1))
                    h = stats.t.ppf(.975, df) * math.sqrt(va + vb)
                    diff = st.mean(A) - st.mean(B)
                    print(f"  {m:10s} {a} - {b_} {metric}: {diff:+.3f} "
                          f"[{diff - h:+.3f}, {diff + h:+.3f}] n={len(A)} vs {len(B)} Welch")
    if "--json" in sys.argv:
        with open(sys.argv[sys.argv.index("--json") + 1], "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=1, default=str)


if __name__ == "__main__":
    main()
