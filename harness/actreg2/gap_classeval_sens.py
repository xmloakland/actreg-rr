"""G1 sensitivity analyses (CPU), pre-registered in runs_gap/classeval/DESIGN.md.

    python -X utf8 -m actreg2.gap_classeval_sens --truncate 448     # budget sensitivity (after the run)
    python -X utf8 -m actreg2.gap_classeval_sens --simulate          # operating characteristics (before)

--truncate N: every held-out generation is cut at its first N generated tokens (the stored token
ids), decoded as the harness decodes, re-scored with `scoring.score_generation`, and the whole
report is recomputed on the cut records (report_trunc<N>.json/md). Labelled sensitivity; it never
changes a verdict.

--simulate: P(held / not resolved / not held) of K-G1 and C-G1 under the frozen statistics, from
the v3 per-task records of the very adapters in scope (K: runs_s1b, seeds 400-402; C: the corpus
test's cells, seeds 600-605; 36 v3 T tasks). Each replicate draws 41 tasks with replacement from
the 36 (one draw for every arm), once as observed ("v3 effect") and once with the two arms of
every pair swapped at random per (seed, task) ("zero effect"; keeps the pairing, mean difference 0).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import config as K
from . import gap_classeval_report as REP
from . import gap_classeval_stats as ST
from .gap_classeval_plan import ACTREG3_SRC, C_SEEDS, OUT_ROOT, check_write, k_differing

V3_S1B = os.path.join(K.REPO, "runs_s1b")
V3_CT = "<root>/actreg3/runs/corpus_test"
SIM_SEED, N_SIM = 20261105, 400


# =========================================================================== truncation
def truncate_records(records: dict, n: int, workers: int = 6) -> dict:
    """Records with every generation cut at n generated tokens and re-scored."""
    from transformers import AutoTokenizer
    from . import config as K
    from . import design as D
    from .scoring import score_generation
    from .gap_classeval_plan import load_tasks
    frozen = D.load_frozen(required=True)
    toks, tasks = {}, {t["id"]: t for t in load_tasks("heldout")}
    out, jobs = {}, []
    with ThreadPoolExecutor(workers) as pool:
        for key, r in records.items():
            m = r["meta"]["model"]
            if m not in toks:
                toks[m] = AutoTokenizer.from_pretrained(K.MODELS[m]["hf"], revision=frozen["revisions"][m])
            recs = []
            for x in r["recs"]:
                if "out_ids" not in x:
                    raise SystemExit("REFUSING: %s has no stored token ids" % key)
                ids = x["out_ids"][:n]
                text = toks[m].decode(ids, skip_special_tokens=True)
                t = tasks[x["id"]]
                y = {**x, "text": text, "out_tokens": len(ids), "hit_max_new": len(ids) >= n}
                jobs.append((y, pool.submit(score_generation, text, t["source"], t["prim_before"],
                                            t["mean_before"], t["test"])))
                recs.append(y)
            out[key] = {"meta": {**r["meta"], "truncated_at": n}, "recs": recs}
        for y, f in jobs:
            y.update(f.result())
            y["code_truncated"] = bool(y["hit_max_new"] and not y["parses"])
    return out


# =========================================================================== simulation
def _cell(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return {r["id"]: float(r["test_pass"]) for r in json.load(f)["recs"]}


def v3_k_arrays() -> tuple[list, dict]:
    """Qwen-3B's 4 groups (3 differing) and stem -> (3 seeds x 36 v3 T tasks) neutral pass."""
    kd = {g: v for g, v in k_differing().items() if v[0] == "qwen3b"}
    arms, ids = {}, None
    for _, a, b in kd.values():
        for stem in (a, b):
            rows = []
            for s in (400, 401, 402):
                c = _cell(os.path.join(V3_S1B, "qwen3b", "cells", "cfT__%s__s%d__neutral.json" % (stem, s)))
                ids = ids or sorted(c)
                rows.append([c[t] for t in ids])
            arms[stem] = np.array(rows)
    groups = [(g, a, b) for g, (_, a, b) in sorted(kd.items())] + [("qwen3b / LoRA plain", "same", "same")]
    return groups, arms


def v3_c_arrays() -> tuple[np.ndarray, np.ndarray]:
    """(6 seeds x 36 tasks) neutral pass of the corpus test's orig and facade adapters, Qwen-3B."""
    def arm(corpus):
        rows, ids = [], None
        for s in C_SEEDS:
            c = _cell(os.path.join(V3_CT, "qwen3b", "cells",
                                   "ct__qwen3b__%s__F1@L25__task__lr0.001__s%d__neutral.json" % (corpus, s)))
            ids = ids or sorted(c)
            rows.append([c[t] for t in ids])
        return np.array(rows)
    return arm("orig"), arm("facade")


def _swap(a: np.ndarray, b: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray]:
    m = rng.random(a.shape) < 0.5
    return np.where(m, b, a), np.where(m, a, b)


def simulate(n_sim: int = N_SIM, n_tasks: int = 41, seed: int = SIM_SEED) -> dict:
    sys.path.insert(0, ACTREG3_SRC) if ACTREG3_SRC not in sys.path else None
    from actreg3 import intervene_stats as IS
    rng = np.random.default_rng(seed)
    groups, arms = v3_k_arrays()
    orig, fac = v3_c_arrays()
    out = {"K-G1": {"v3 effect": {}, "zero effect": {}}, "C-G1": {"v3 effect": {}, "zero effect": {}},
           "K-G1-NI": {"v3 effect": {}, "zero effect": {}}}
    for i in range(n_sim):
        idx = rng.integers(0, arms[groups[0][1]].shape[1], n_tasks)
        for scen in ("v3 effect", "zero effect"):
            ka = {s: v[:, idx] for s, v in arms.items()}
            if scen == "zero effect":
                for _, a, b in groups[:-1]:
                    ka[a], ka[b] = _swap(ka[a], ka[b], rng)
            r = ST.k_paired(groups, ka, seed=int(rng.integers(1 << 30)))
            for name, v in (("K-G1", ST.v_superior(r["lo"], r["hi"])),
                            ("K-G1-NI", ST.v_noninferior(r["estimate"], r["lo"], REP.MARGIN))):
                out[name][scen][v] = out[name][scen].get(v, 0) + 1
            o, f = orig[:, idx], fac[:, idx]
            if scen == "zero effect":
                o, f = _swap(o, f, rng)
            c = ST.c_pooled({"qwen3b": f - o}, seed=int(rng.integers(1 << 30)))
            p = IS.pooled_test({"qwen3b": list(f.mean(1) - o.mean(1))})["p"]
            v = ST.v_positive(c["estimate"], c["lo"], p)
            out["C-G1"][scen][v] = out["C-G1"][scen].get(v, 0) + 1
    g, a = v3_k_arrays()
    eff = {"K": {n: float(arms[x].mean() - arms[y].mean()) for n, x, y in g[:-1]},
           "K_mean_4_groups": float(np.mean([arms[x].mean() - arms[y].mean() for _, x, y in g[:-1]] + [0.0])),
           "C": float((fac - orig).mean())}
    return {"n_sim": n_sim, "n_tasks": n_tasks, "seed": seed, "v3_effects": eff,
            "share": {p: {s: {v: c / n_sim for v, c in d.items()} for s, d in sc.items()} for p, sc in out.items()}}


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--truncate", type=int)
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--n-sim", type=int, default=N_SIM)
    a = ap.parse_args(argv)
    if a.simulate:
        res = simulate(a.n_sim)
        path = check_write(os.path.join(OUT_ROOT, "simulation.json"))
        with open(path, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
        print(json.dumps(res, indent=1))
    if a.truncate:
        res = REP.analyse_records(truncate_records(REP.load_records("heldout"), a.truncate), "heldout")
        res["sensitivity"] = "every generation cut at %d generated tokens and re-scored" % a.truncate
        out = check_write(os.path.join(OUT_ROOT, "heldout"))
        with open(os.path.join(out, "report_trunc%d.json" % a.truncate), "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1, default=float)
        with open(os.path.join(out, "report_trunc%d.md" % a.truncate), "w", encoding="utf-8") as f:
            f.write("Sensitivity: %s.\n\n" % res["sensitivity"] + REP.markdown(res))
        print(REP.markdown(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
