"""Read the factors studies' stored cells and apply K's selection rule and the third-seed rule
(runs_factors/DESIGN.md). CPU only, reads `<out>/<model>/cells/<key>.json`, writes nothing unless
`--out` is given.

    python -m actreg2.factors_report --study s5 [--third-seed] [--out file.json]
"""
from __future__ import annotations

import argparse
import json
import os
import re
from collections import defaultdict

from . import factors_jobs as J

SAFE_MARGIN = 0.05          # DESIGN.md selection rule: V neutral pass >= base - 0.05
THIRD_SEED_GAP = 0.15       # DESIGN.md third-seed rule
N_V = 30                    # V = first 30 of part A's tasks, T = the last 36


def out_dir() -> str:
    return os.environ.get("ACTREG2_OUT", os.path.join(J.K.REPO, "runs_factors"))


def _load(model: str, key: str) -> dict | None:
    p = os.path.join(out_dir(), model, "cells", key + ".json")
    if not os.path.isfile(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def base_rate(model: str, part: str, prompt: str, field: str) -> float:
    d = _load(model, "fxA__base-%s__%s" % (model, prompt))
    recs = d["recs"][:N_V] if part == "V" else d["recs"][N_V:]
    key = {"pass": "test_pass", "joint": "joint"}[field]
    return sum(bool(r[key]) for r in recs) / len(recs)


def cell_rate(c, seed: int, part: str, prompt: str, field: str) -> float | None:
    e = J.FEval(c.model, J.FTrain(c.model, c.spec, seed), prompt, part)
    d = _load(c.model, e.key)
    return None if d is None else float(d["summary"][field])


def set_name(c) -> str:
    """The layer set / level a cell belongs to: its name without the lr suffix."""
    return re.sub(r"\.lr[^.]+(\.[^.]+)?$", "", c.name) if ".lr" in c.name else c.name


def table(study: str, seeds) -> dict:
    """{set: {lr: {measure: mean over the seeds present, 'n_seeds': k}}}; measures are
    V/T x neutral/directive x pass/joint. `seeds` is a tuple, or a callable cell -> seeds."""
    out: dict = defaultdict(dict)
    for c in J.cells(study):
        row, n = {}, 0
        cs = seeds(c) if callable(seeds) else seeds      # a callable is a per-cell seed policy
        for part in ("V", "T"):
            for prompt in J.PROMPTS:
                for field in ("pass", "joint"):
                    vals = [v for s in cs if (v := cell_rate(c, s, part, prompt, field)) is not None]
                    row["%s_%s_%s" % (part, prompt, field)] = sum(vals) / len(vals) if vals else None
                    n = max(n, len(vals))
        row["n_seeds"] = n
        row["model"] = c.model
        out[set_name(c)][c.spec.lr if c.lr_ref is None else c.lr_ref] = row
    return dict(out)


def select(rows: dict) -> tuple:
    """K's rule on V: among lrs with V neutral pass >= base V neutral pass - 0.05, the highest
    V directive joint (ties: lower lr). Returns (lr, safe); with no safe lr, the lowest lr."""
    lrs = sorted(rows)
    m = rows[lrs[0]]["model"]
    floor = base_rate(m, "V", "neutral", "pass") - SAFE_MARGIN
    ok = [lr for lr in lrs if rows[lr]["V_neutral_pass"] is not None
          and rows[lr]["V_neutral_pass"] >= floor - 1e-12]
    if not ok:
        return lrs[0], False
    best = max(rows[lr]["V_directive_joint"] for lr in ok)
    return min(lr for lr in ok if rows[lr]["V_directive_joint"] >= best - 1e-12), True


def selected(study: str, seeds) -> dict:
    res = {}
    for name, rows in table(study, seeds).items():
        if any(r["n_seeds"] == 0 for r in rows.values()):
            continue
        lr, safe = select(rows)
        res[name] = {"model": rows[lr]["model"], "lr": lr, "safe": safe,
                     **{k: v for k, v in rows[lr].items() if k not in ("model",)}}
    return res


def ref_of(study: str, name: str) -> str | None:
    """The comparison set for the third-seed rule: s5 -> the model's ref; fullft -> its F1."""
    parts = name.split(".")
    if study == "s5":
        return None if parts[2] == "ref" else "s5.%s.ref" % parts[1]
    if study == "fullft":
        return None if parts[2] == "F1" else "fullft.%s.F1" % parts[1]
    return None


def third_seed_levels(study: str, seeds=(700, 701)) -> list:
    sel = selected(study, seeds)
    out = []
    for name, r in sel.items():
        ref = ref_of(study, name)
        if ref is None or ref not in sel:
            continue
        gap = r["T_directive_joint"] - sel[ref]["T_directive_joint"]
        if abs(gap) < THIRD_SEED_GAP:
            out.append({"set": name, "ref": ref, "gap": round(gap, 3), "lr": r["lr"]})
    return out


def s4_brackets(seeds=(700, 701)) -> list:
    """Per (model, family): the two lrs bracketing the largest drop in T neutral pass."""
    out = []
    for name, rows in table("s4", seeds).items():
        lrs = sorted(rows)
        p = [rows[lr]["T_neutral_pass"] for lr in lrs]
        drops = [(p[i] - p[i + 1], i) for i in range(len(p) - 1) if None not in (p[i], p[i + 1])]
        if drops:
            d, i = max(drops)
            out.append({"set": name, "lrs": [lrs[i], lrs[i + 1]], "drop": round(d, 3)})
    return out


def third_seed_cells(study: str, seeds=(700, 701)) -> list:
    """Cell names seed 702 runs for: every lr of each flagged set and of its reference set
    (selection needs the whole grid); for s4 the two bracketing lrs of each set."""
    if study == "s4":
        want = {(b["set"], lr) for b in s4_brackets(seeds) for lr in b["lrs"]}
        return [c.name for c in J.cells("s4") if (set_name(c), c.spec.lr) in want]
    sets = set()
    for t in third_seed_levels(study, seeds):
        sets |= {t["set"], t["ref"]}
    return [c.name for c in J.cells(study) if set_name(c) in sets]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", required=True)
    ap.add_argument("--seeds", default="700,701")
    ap.add_argument("--third-seed", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--cells", help="write the third-seed cell names (JSON list) to this file")
    a = ap.parse_args(argv)
    seeds = J.parse_seeds(a.seeds)
    if a.cells:
        if os.path.exists(a.cells):
            raise SystemExit("REFUSING: %s exists" % a.cells)
        names = third_seed_cells(a.study, seeds)
        with open(a.cells, "w", encoding="utf-8") as f:
            json.dump(names, f, indent=1)
        print(len(names), "cells ->", a.cells)
        return 0
    res = {"study": a.study, "seeds": list(seeds), "selected": selected(a.study, seeds)}
    if a.third_seed:
        res["third_seed"] = s4_brackets(seeds) if a.study == "s4" else third_seed_levels(a.study, seeds)
    if a.out:
        if os.path.exists(a.out):
            raise SystemExit("REFUSING: %s exists" % a.out)
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
    print(json.dumps(res.get("third_seed", res["selected"]), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
