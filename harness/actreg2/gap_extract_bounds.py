"""K-A, part 2: how far can the extractor quirk move the headline numbers? CPU only.

    python -X utf8 -m actreg2.gap_extract_bounds build      # sandboxes: frozen copy + upper bound
    python -X utf8 -m actreg2.gap_extract_bounds reports    # re-run the paper's report scripts
    python -X utf8 -m actreg2.gap_extract_bounds compare    # diff -> runs_gap/extract_audit/

The raw model text is not stored, so a flagged record (stored extraction empty) cannot be
re-extracted. What can be computed is a bound. Two sandboxes are built from copies of the run
trees (cell JSON and sidecars only; adapters and features are not copied; the originals are
only read):

  frozen  an unchanged copy: the paper's report scripts re-run on it must reproduce the stored
          outputs exactly (checks that the sandbox runs the same analysis);
  upper   every record with an empty stored extraction is counted as a success (test pass,
          raw pass and joint-win True; the cell summary's pass and joint recomputed). This is
          the most the quirk could have taken from any cell's rate: each such rate's true value
          lies between the frozen value and this one.

For a difference A - B the bound is [frozen - shift_B, frozen + shift_A], shift = upper - frozen
of each arm's mean (both arms are moved together in `upper`, which is one point in that
range). The same report scripts are then re-run on each sandbox (analysis, confirm --report,
confirm2 --report, effectiveness, rule_compare, k_report, confirm.decide) with the output
trees redirected into the sandbox, never into the repository.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

from . import config as K
from . import gap_extract_audit as A

# Same drive as the repo (effectiveness.py takes relative paths to it), outside the repo.
SB = os.environ.get("ACTREG_GAP_SB", os.path.join(os.path.dirname(K.REPO), "actreg_gap_sb"))
SKIP_EXT = (".pt", ".npz", ".tmp")
PY = sys.executable
HARNESS = K.HARNESS
ANALYSIS = os.path.join(HARNESS, "analysis")
MODELS = ("qwen3b", "sc2_3b", "granite3b", "qwen7b")


# =========================================================================== sandboxes
def flip_upper(obj: dict) -> int:
    """Count every empty-extraction record of a cell as a success; returns how many."""
    n = 0
    for r in obj["recs"]:
        if A.flag(r) == "empty":
            r["test_pass"] = r["raw_pass"] = r["joint"] = True
            n += 1
    s = obj.get("summary")
    if n and isinstance(s, dict) and "pass" in s:
        recs = obj["recs"]
        s["pass"] = sum(bool(r["test_pass"]) for r in recs) / len(recs)
        s["joint"] = sum(bool(r["joint"]) for r in recs) / len(recs)
    return n


def copy_tree(src: str, dst: str, scenario: str) -> dict:
    """Copy src to dst without adapters/features; in 'upper', flip the empty records."""
    n_files = n_flipped = 0
    for dp, _, files in os.walk(src):
        rel = os.path.relpath(dp, src)
        out = os.path.join(dst, rel)
        os.makedirs(out, exist_ok=True)
        for f in files:
            if f.endswith(SKIP_EXT):
                continue
            s, d = os.path.join(dp, f), os.path.join(out, f)
            n_files += 1
            if scenario == "upper" and f.endswith(".json") and "cells" in dp:
                with open(s, encoding="utf-8") as fh:
                    obj = json.load(fh)
                if isinstance(obj, dict) and isinstance(obj.get("recs"), list):
                    k = flip_upper(obj)
                    if k:
                        n_flipped += k
                        with open(d, "w", encoding="utf-8") as fh:
                            json.dump(obj, fh)
                        continue
            shutil.copy2(s, d)
    return {"files": n_files, "flipped": n_flipped}


def build(scenarios: tuple = ("frozen", "upper")) -> dict:
    res = {}
    for sc in scenarios:
        root = os.path.join(SB, sc)
        if os.path.exists(root):
            shutil.rmtree(root)
        res[sc] = {study: copy_tree(src, os.path.join(root, os.path.basename(src)), sc)
                   for study, src in A.ROOTS.items()}
        print(sc, res[sc], flush=True)
    return res


# =========================================================================== reports
def _env(root: str, **extra: str) -> dict:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONUTF8="1",
               ACTREG_RR_MAIN=os.path.join(root, "runs"),
               ACTREG_RR_NEXT=os.path.join(root, "runs_next"),
               ACTREG_RR_CONFIRM=os.path.join(root, "runs_confirm"),
               ACTREG_RR_S1B=os.path.join(root, "runs_s1b"))
    env.update(extra)
    return env


def commands(root: str) -> list:
    """(name, argv, env, cwd) of every report re-run on one sandbox; outputs under root."""
    o = os.path.join(root, "_out")
    t = lambda name: os.path.join(root, name)  # noqa: E731
    return [
        ("analysis", [PY, "-X", "utf8", "-m", "actreg2.analysis"],
         _env(root, ACTREG2_OUT=t("runs")), HARNESS),
        ("confirm", [PY, "-X", "utf8", "-m", "actreg2.confirm", "--report"],
         _env(root, ACTREG2_OUT=t("runs_confirm")), HARNESS),
        ("confirm2", [PY, "-X", "utf8", "-m", "actreg2.confirm2", "--report"],
         _env(root, ACTREG2_OUT=t("runs_confirm2")), HARNESS),
        ("effectiveness", [PY, "-X", "utf8", os.path.join(ANALYSIS, "effectiveness.py"),
                           "--json", os.path.join(o, "effectiveness.json"),
                           "--md", os.path.join(o, "effectiveness.md"),
                           "--gen", os.path.join(o, "gen"), "--confirm", t("runs_confirm"),
                           "--confirm2", t("runs_confirm2")], _env(root), K.REPO),
        ("rule_compare", [PY, "-X", "utf8", os.path.join(ANALYSIS, "rule_compare.py"),
                          "--json", os.path.join(o, "rule_compare.json"),
                          "--md", os.path.join(o, "rule_compare.md"),
                          "--gen", os.path.join(o, "gen"), "--csv-dir", o], _env(root), K.REPO),
        ("k_report", [PY, "-X", "utf8", "-m", "actreg2.k_report",
                      "--out", os.path.join(o, "k_report.json")],
         _env(root, ACTREG2_OUT=t("runs_factors")), HARNESS),
        ("decide", [PY, "-X", "utf8", "-m", "actreg2.gap_extract_bounds", "decide",
                    os.path.join(o, "decide.json")],
         _env(root, ACTREG2_OUT=t("runs_confirm")), HARNESS),
        ("main_table", [PY, "-X", "utf8", "-m", "actreg2.gap_extract_bounds", "main_table",
                        os.path.join(o, "main_table.json")],
         _env(root, ACTREG2_OUT=t("runs")), HARNESS),
    ]


def run_reports(scenarios: tuple = ("frozen", "upper"), only: tuple = (), log=print) -> dict:
    """Re-run the reports; the paper's generated tables are copied into the sandbox's gen/
    first (effectiveness.py reads two of them for its cross-check; nothing is written back)."""
    status = {}
    gen_src = os.path.join(K.REPO, "paper", "manuscript", "sections", "gen")
    for sc in scenarios:
        root = os.path.join(SB, sc)
        gen = os.path.join(root, "_out", "gen")
        os.makedirs(gen, exist_ok=True)
        for f in os.listdir(gen_src):
            if f.endswith(".tex"):
                shutil.copy2(os.path.join(gen_src, f), os.path.join(gen, f))
        for name, argv, env, cwd in commands(root):
            if only and name not in only:
                continue
            p = subprocess.run(argv, env=env, cwd=cwd, capture_output=True, text=True,
                               encoding="utf-8", errors="replace")
            with open(os.path.join(root, "_out", name + ".log"), "w", encoding="utf-8") as fh:
                fh.write("$ %s\n%s\n--- stderr\n%s\nEXIT %d\n" % (" ".join(argv), p.stdout,
                                                                   p.stderr, p.returncode))
            status["%s/%s" % (sc, name)] = p.returncode
            log("%s/%s exit %d" % (sc, name, p.returncode), flush=True)
    return status


# =========================================================================== workers
def worker_decide(out: str) -> None:
    """confirm.decide on the sandbox's selection cells (pure reading) for every model."""
    from . import confirm as C
    C.resolve_out()
    res = {}
    for m in MODELS:
        stored = C.load_selected(m) or {}
        d = C.decide(m, with_escalation=bool(stored.get("escalated")))
        res[m] = {a: (p and {k: p.get(k) for k in ("cell", "lam", "lr", "edits")})
                  for a, p in d["picks"].items()}
    A.write_json(out, res)


def worker_main_table(out: str) -> None:
    """The main-study table of the text: per arm the mean neutral pass over the 60 runs and
    the runs below the collapse threshold (0.30), plus base neutral pass, Qwen-3B."""
    import numpy as np
    from . import analysis as AN
    from . import design as D
    fz = D.load_frozen()
    c = AN.load_cells(K.PRIMARY_MODEL, fz)
    res = {"base_neutral_pass": AN.det(c, "base", "neutral", "pass"),
           "base_directive_joint": AN.det(c, "base", "directive", "joint")}
    for name, (fam, obj, gate) in {"plain_edit": ("F1", "task", None),
                                   "actreg_edit": ("F1", "probe", "sel"),
                                   "plain_lora": ("F2", "task", None),
                                   "actreg_lora": ("F2", "probe", "sel")}.items():
        v = AN.series(c, fam, obj, gate, "neutral", "pass")
        j = AN.series(c, fam, obj, gate, "directive", "joint")
        res[name] = {"n": len(v), "neutral_pass": float(np.mean(list(v.values()))),
                     "n_collapsed": int(sum(x < 0.30 for x in v.values())),
                     "directive_joint": float(np.mean(list(j.values())))}
    A.write_json(out, res)


# =========================================================================== compare
OUTPUTS = {"RESULTS": ("runs/RESULTS.json", "runs/RESULTS.json"),
           "CONFIRM": ("runs_confirm/CONFIRM_RESULTS.json", "runs_confirm/CONFIRM_RESULTS.json"),
           "CONFIRM2": ("runs_confirm2/CONFIRM2_RESULTS.json",
                        "runs_confirm2/CONFIRM2_RESULTS.json"),
           "effectiveness": ("_out/effectiveness.json", "harness/analysis/effectiveness.json"),
           "rule_compare": ("_out/rule_compare.json", "harness/analysis/rule_compare.json"),
           "k_report": ("_out/k_report.json", "runs_factors/k_report.json"),
           "decide": ("_out/decide.json", None),
           "main_table": ("_out/main_table.json", None)}


def flatten(obj, prefix: str = "") -> dict:
    """path -> number|bool|str leaves (lists indexed); private keys (leading _) skipped."""
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).startswith("_"):
                continue
            out.update(flatten(v, "%s.%s" % (prefix, k) if prefix else str(k)))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.update(flatten(v, "%s[%d]" % (prefix, i)))
    else:
        out[prefix] = obj
    return out


def load(path: str | None) -> dict | None:
    if not path or not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def numeric(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and x == x


def diff(a: dict, b: dict, tol: float = 1e-9) -> list:
    """Leaves of two flattened outputs that differ (numbers beyond tol; others by value)."""
    rows = []
    for k in sorted(set(a) | set(b)):
        x, y = a.get(k), b.get(k)
        if numeric(x) and numeric(y):
            if abs(x - y) > tol:
                rows.append((k, x, y))
        elif x != y and not (isinstance(x, float) and isinstance(y, float)):
            rows.append((k, x, y))
    return rows


def compare() -> dict:
    """Stored vs frozen sandbox (must be equal up to paths and timestamps) and frozen vs
    upper (the bound), output by output."""
    res = {}
    for name, (sb_rel, stored_rel) in OUTPUTS.items():
        fr = load(os.path.join(SB, "frozen", sb_rel))
        up = load(os.path.join(SB, "upper", sb_rel))
        st = load(os.path.join(K.REPO, stored_rel)) if stored_rel else None
        ff, fu = flatten(fr or {}), flatten(up or {})
        rep = [r for r in diff(flatten(st), ff) if numeric(r[1]) or isinstance(r[1], bool)] \
            if st is not None else None
        res[name] = {"present": fr is not None and up is not None,
                     "n_leaves": len(ff),
                     "reproduces_stored": None if rep is None else not rep,
                     "stored_vs_frozen_numeric_diffs": None if rep is None else rep[:50],
                     "frozen_vs_upper": diff(ff, fu)}
    return res


def main(argv: list | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd = argv[0] if argv else "all"
    if cmd == "decide":
        worker_decide(argv[1])
    elif cmd == "main_table":
        worker_main_table(argv[1])
    elif cmd == "build":
        A.write_json(os.path.join(SB, "build.json"), build())
    elif cmd == "reports":
        st = run_reports(only=tuple(argv[1:]))
        prev = load(os.path.join(SB, "reports_status.json")) or {}
        A.write_json(os.path.join(SB, "reports_status.json"), {**prev, **st})
    elif cmd == "compare":
        A.write_json(os.path.join(A.OUT_DIR, "compare.json"), compare())
    else:
        raise SystemExit("usage: build | reports | compare")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
