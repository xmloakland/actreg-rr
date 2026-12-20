"""Data layer of rule_compare.py: stored cells -> per-run metrics -> candidate sets.

Read-only on the run trees. The loader mirrors select_config.load() (same file patterns,
regexes and 66-task check) but keeps compact per-task records (pass, joint, mean_red, the
stripped generation) and a manifest of every cell it used, so that run-level metrics other
than pass and joint-win can be computed: the 'unchanged' share (output equal to the base
model's neutral output after str.strip(), the convention of effectiveness.py /
fill_confirm.mechanism) and the LCOM4 reduction of passing directive outputs (mean_red,
pooled over runs x tasks; records with mean_red None, i.e. unparseable outputs, are left
out and counted).

A training run enters a setting only when both of its prompt cells are stored, so that a
bootstrap can resample whole runs; a setting is a candidate with at least MIN_RUNS such
runs. The analysis unit is the (model, approach) group of select_config.GROUPS (saturating
gate and sham excluded). The paper's escalation step is reported as extra groups: when no
one-edit setting of an edit approach is safe on V, its one-edit and three-edit settings
together form an 'escalated' candidate set, seen by every rule.
"""
from __future__ import annotations

import ast
import collections
import glob
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import select_config as sc  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
MAIN_TREE = os.environ.get("ACTREG_RR_MAIN", sc.MAIN)
NEXT_TREE = os.environ.get("ACTREG_RR_NEXT", r"<root>/actreg_rr_locus/runs_next")
HASHED = [os.path.join(MAIN_TREE, "RESULTS.json"), os.path.join(MAIN_TREE, "ledger.jsonl"),
          os.path.join(NEXT_TREE, "NEXT_RESULTS.json")]
DELTA = sc.DELTA                                  # 0.05 safety margin, V and T alike
TOL = 1e-9
COLLAPSE = 0.30                                   # abs30: the registered absolute line on T neutral pass
COLLAPSE_REL = 0.5                                # rel50: below half the base model's T neutral pass
COLLAPSE_DEF = "rel50"                            # definition used for the "collapsed" share ("abs30" keeps 0.30)
EPS = 1e-9                                        # a run exactly on the relative line is not below it
MIN_RUNS = 3
APPROACHES = ["edit plain", "edit + ActReg", "LoRA plain", "LoRA + ActReg"]
ESCALATE = {"edit plain": "3 edits plain", "edit + ActReg": "3 edits + ActReg"}
PLAIN_OF = {"edit plain": "edit + ActReg", "LoRA plain": "LoRA + ActReg"}
CALIB_FILE = {"edit + ActReg": "calib_F1.json", "LoRA + ActReg": "calib_F2.json"}
# tab:transfer / Section 3: Qwen-3B kept the earlier study's values; no calib_F1 is stored for it
DOCUMENTED = {("qwen3b", "edit + ActReg"): (3.0, 1e-3)}
COLS = ("v_pass", "v_joint", "v_unchanged", "t_pass", "t_joint", "t_unchanged",
        "red_sum", "red_n", "red_none", "loss")
_LOSS: dict = {}


# ----------------------------------------------------------------------------- loading
def compact(recs: list) -> list:
    return [(float(r["test_pass"]), float(r["joint"]), r["mean_red"], r["gen"].strip())
            for r in recs]


def loss_final(adapters_dir: str, arm: str) -> float:
    """diag.loss_final of a run's adapter sidecar <adapters_dir>/<arm>.json (the last step's
    training objective, l_task + lambda * gate * l_align); NaN when absent or unparseable."""
    p = os.path.join(adapters_dir, arm + ".json")
    if p not in _LOSS:
        val = float("nan")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as fh:
                diag = json.load(fh).get("diag")
            if isinstance(diag, str):
                try:
                    diag = ast.literal_eval(diag)
                except (ValueError, SyntaxError):
                    diag = None
            if isinstance(diag, dict) and diag.get("loss_final") is not None:
                val = float(diag["loss_final"])
        _LOSS[p] = val
    return _LOSS[p]


def arm_of(tree: str, name: str, prompt: str) -> str:
    """Cell file stem -> training-run key (the adapter sidecar's basename)."""
    stem = name[: -len("__" + prompt)]
    return stem[len("bench__"):] if tree == "main" else stem[len("nxbench__"):]


def parse_name(model: str, name: str) -> tuple | None:
    """('base', prompt) or (key, seed, prompt); None for a file select_config ignores."""
    mb = sc.RE_BASE.match(name)
    if mb:
        return "base", mb.group(1)
    mm = sc.RE_MAIN.match(name)
    if mm:
        _, fam, obj, gate, lam, lr, seed, pr = mm.groups()
        fam = {"F1": "edit@probe", "F2": "lora@all", "F3": "edit64@probe"}[fam]
    else:
        mm = sc.RE_NEXT.match(name)
        if not mm:
            return None
        _, famtag, corpus, obj, gate, lam, lr, seed, pr = mm.groups()
        if corpus != "syn":
            return None
        f_, loc = famtag.split("@")
        fam = ("edit@probe" if loc == sc.PROBE[model] else "edit@" + loc) if f_ == "F1" \
            else "lora@" + loc
    return (model, fam, obj, gate, float(lam), float(lr)), int(seed), pr


def load_full(models: list | None = None) -> tuple:
    """All 66 tasks of every usable cell: cells[key][seed][prompt] = recs (66 compact
    records, benchmark order); base[model][prompt] = recs; manifest. The split into V and T
    is applied afterwards by apply_split(), so alternative splits re-use one load."""
    cells: dict = collections.defaultdict(lambda: collections.defaultdict(dict))
    base: dict = collections.defaultdict(dict)
    manifest: dict = {"trees": {"main": MAIN_TREE, "next": NEXT_TREE}, "models": {},
                      "hashes": {p.replace("\\", "/"): sha256(p) for p in HASHED}}
    order = None
    for m in models or sc.MODELS:
        manifest["models"][m] = {}
        for tree, root, pat in (("main", MAIN_TREE, "bench__*"), ("next", NEXT_TREE, "nxbench__*")):
            used, skipped = [], 0
            for f in sorted(glob.glob(os.path.join(root, m, "cells", pat + ".json"))):
                name = os.path.basename(f)[:-5]
                parsed = parse_name(m, name)
                with open(f, encoding="utf-8") as fh:
                    d = json.load(fh)
                ids = [r["id"] for r in d["recs"]]
                if parsed is None or len(ids) != 66:
                    skipped += 1
                    continue
                order = order or ids
                assert ids == order, name
                recs = compact(d["recs"])
                if parsed[0] == "base":
                    base[m][parsed[1]] = recs
                else:
                    cells[parsed[0]][parsed[1]][parsed[2]] = recs
                    cells[parsed[0]][parsed[1]]["arm"] = (os.path.join(root, m, "adapters"),
                                                         arm_of(tree, name, parsed[2]))
                used.append(name)
            manifest["models"][m][tree] = {"root": root, "n_cells": len(used),
                                           "n_skipped": skipped, "cells": used}
    manifest["task_order"] = order
    return cells, base, manifest


PRIMARY_SPLIT = (list(range(sc.N_VAL)), list(range(sc.N_VAL, 66)))   # V: first 30; T: last 36


def apply_split(cells: dict, base: dict, split: tuple = PRIMARY_SPLIT) -> tuple:
    """(V, T) views of load_full's output for a split = (V indices, T indices)."""
    vi, ti = split
    cut = lambda recs: ([recs[i] for i in vi], [recs[i] for i in ti])  # noqa: E731
    out_cells: dict = {}
    for key, seeds in cells.items():
        out_cells[key] = {s: {pr: (cut(v) if pr != "arm" else v) for pr, v in d.items()}
                          for s, d in seeds.items()}
    out_base = {m: {pr: cut(v) for pr, v in d.items()} for m, d in base.items()}
    return out_cells, out_base


def load_raw(models: list | None = None, split: tuple = PRIMARY_SPLIT) -> tuple:
    """cells[key][seed][prompt] = (V recs, T recs); base[model][prompt] = (V, T); manifest."""
    cells, base, manifest = load_full(models)
    cells, base = apply_split(cells, base, split)
    return cells, base, manifest


def task_difficulty(path: str | None = None) -> list:
    """Difficulty label per benchmark task, in benchmark order (harness/assets task file)."""
    p = path or os.path.join(ROOT, "harness", "assets", "exec_bench_v3_tasks.json")
    with open(p, encoding="utf-8") as fh:
        tasks = json.load(fh)["tasks"]
    assert len(tasks) == 66, len(tasks)
    return [t["difficulty"] for t in tasks]


def sha256(path: str) -> str | None:
    if not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------------- per run
def run_row(run: dict, base_n: tuple) -> list:
    """One training run's row (COLS) from its two prompt cells; base_n = base neutral (V, T)."""
    n_v, n_t = run["neutral"]
    d_v, d_t = run["directive"]
    red = [r[2] for r in d_t if r[0] and r[2] is not None]
    none = sum(1 for r in d_t if r[0] and r[2] is None)
    same = lambda rs, bs: np.mean([r[3] == b[3] for r, b in zip(rs, bs)])  # noqa: E731
    return [np.mean([r[0] for r in n_v]), np.mean([r[1] for r in d_v]), same(n_v, base_n[0]),
            np.mean([r[0] for r in n_t]), np.mean([r[1] for r in d_t]), same(n_t, base_n[1]),
            float(sum(red)), float(len(red)), float(none),
            loss_final(*run["arm"]) if "arm" in run else float("nan")]


def collapse_line(base_t_pass: float) -> float:
    """T neutral-pass line below which a run is collapsed, under COLLAPSE_DEF."""
    if COLLAPSE_DEF == "abs30":
        return COLLAPSE
    return COLLAPSE_REL * base_t_pass - EPS


def loss_mean(col: np.ndarray) -> float:
    ok = col[np.isfinite(col)]
    return float(ok.mean()) if ok.size else float("nan")


def layers_of(model: str, fam: str) -> str:
    if fam == "edit@probe":
        return sc.PROBE[model][1:]
    if fam.startswith("lora@"):
        return "all (LoRA)"
    return ", ".join(fam.split("@")[1][1:].split("."))


def build_setting(model: str, key: tuple, cell: dict, base_n: tuple) -> dict | None:
    seeds = sorted(s for s, v in cell.items() if "neutral" in v and "directive" in v)
    if len(seeds) < MIN_RUNS:
        return None
    runs = np.array([run_row(cell[s], base_n) for s in seeds], float)
    return {"key": list(key), "model": model, "fam": key[1], "lam": float(key[4]),
            "lr": float(key[5]), "three": "." in key[1], "layers": layers_of(model, key[1]),
            "seeds": seeds, "n": len(seeds), "runs": runs,
            "line_T": collapse_line(float(np.mean([r[0] for r in base_n[1]])))}


def summarize(setting: dict, runs: np.ndarray | None = None) -> dict:
    """Mean over runs of the V and T outcomes (full data or a resample)."""
    r = setting["runs"] if runs is None else runs
    m = r.mean(axis=0)
    red_n = r[:, 7].sum()
    return {**{k: setting[k] for k in ("key", "lam", "lr", "three", "layers", "fam")},
            "n": int(r.shape[0]), "V_neutral": float(m[0]), "V_directive": float(m[1]),
            "V_unchanged": float(m[2]), "T_neutral": float(m[3]), "T_directive": float(m[4]),
            "collapsed": float((r[:, 3] < setting["line_T"]).mean()), "unchanged": float(m[5]),
            "lcom4": float(r[:, 6].sum() / red_n) if red_n else float("nan"),
            "n_passing_scored": int(red_n), "n_passing_unscored": int(r[:, 8].sum()),
            "loss": loss_mean(r[:, 9]), "n_loss_missing": int((~np.isfinite(r[:, 9])).sum())}


def is_safe(s: dict, base_v: float) -> bool:
    return s["V_neutral"] >= base_v - DELTA - TOL


# ----------------------------------------------------------------------------- candidates
def base_scores(base: dict, model: str) -> dict:
    b = base[model]

    def mean_of(prompt: str, part: int, col: int) -> float:
        return float(np.mean([r[col] for r in b[prompt][part]]))
    return {"V_pass": mean_of("neutral", 0, 0), "T_pass": mean_of("neutral", 1, 0),
            "V_joint": mean_of("directive", 0, 1), "T_joint": mean_of("directive", 1, 1)}


def settings_by_group(model: str, cells: dict, base: dict) -> dict:
    """group -> sorted candidate settings of one model (no saturating gate, no sham)."""
    base_n = base[model]["neutral"]
    out = {g: [] for g in sc.GROUPS}
    for key, cell in sorted(cells.items()):
        if key[0] != model or key[3] == "sat" or key[2] == "sham":
            continue
        s = build_setting(model, key, cell, base_n)
        if s is None:
            continue
        for g, pred in sc.GROUPS.items():
            if pred(key):
                out[g].append(s)
    return out


def loss_coverage(groups: dict) -> dict:
    """Runs with and without a parseable loss_final sidecar over a model's candidates."""
    runs = [s["runs"][:, 9] for g in groups.values() for s in g]
    n = sum(int(r.size) for r in runs)
    missing = sum(int((~np.isfinite(r)).sum()) for r in runs)
    return {"n_runs": n, "n_loss_missing": missing}


def analysis_groups(groups: dict, base_v: float) -> list:
    """[(name, approach, candidates, kind)]: the six select_config groups, then the escalated
    candidate sets of edit approaches that have no safe one-edit setting."""
    out = [(g, g, groups[g], "group") for g in sc.GROUPS if groups[g]]
    for a, three in ESCALATE.items():
        if groups[a] and groups[three] and not any(is_safe(summarize(s), base_v) for s in groups[a]):
            out.append((a + " (escalated)", a, groups[a] + groups[three], "escalated"))
    return out


# ----------------------------------------------------------------------------- inherited rule
def read_calib(model: str, approach: str) -> dict | None:
    p = os.path.join(MAIN_TREE, model, CALIB_FILE[approach])
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def calib_pick(calib: dict, present: set) -> tuple | None:
    """argmax(dev joint, dev mean_red) over grid entries that are stored candidates; ties go
    to the earlier grid entry (lambda outer, lr inner), as the calibration's own rule."""
    best = None
    for g in calib["grid"]:
        k = (float(g["lambda"]), float(g["lr"]))
        if k not in present:
            continue
        score = (g["joint"], g["mean_red"])
        if best is None or score > best[0]:
            best = (score, k)
    return None if best is None else best[1]


def inherited_spec(model: str, groups: dict) -> dict:
    """approach -> {'lam','lr','source'}: the development-split rule of the main study.

    ActReg approaches: calib_F1/F2.json (fields grid[].lambda, grid[].lr, grid[].joint,
    grid[].mean_red, rule, chosen) where stored, else the documented pick; a plain approach
    takes the learning rate of its ActReg counterpart (the main study ran plain and ActReg at
    the same setting) with lambda 0.
    """
    out = {}
    for a in ("edit + ActReg", "LoRA + ActReg"):
        present = {(s["lam"], s["lr"]) for s in groups[a] if not s["three"]}
        calib = read_calib(model, a)
        if calib is not None:
            k = calib_pick(calib, present)
            if k is not None:
                ch = (float(calib["chosen"]["lambda"]), float(calib["chosen"]["lr"]))
                in_grid = [g for g in calib["grid"] if (float(g["lambda"]), float(g["lr"])) in present]
                out[a] = {"lam": k[0], "lr": k[1], "source": CALIB_FILE[a],
                          "calib_rule": calib["rule"], "calib_chosen": list(ch),
                          "equals_calib_chosen": k == ch, "grid_entries_in_candidates": len(in_grid)}
                continue
        if (model, a) in DOCUMENTED:
            lam, lr = DOCUMENTED[(model, a)]
            out[a] = {"lam": lam, "lr": lr, "source": "documented (tab:transfer; no calib file)"}
    for plain, actreg in PLAIN_OF.items():
        if actreg in out and groups[plain]:
            out[plain] = {"lam": 0.0, "lr": out[actreg]["lr"],
                          "source": "lr of the inherited %s setting, lambda 0" % actreg}
    return out
