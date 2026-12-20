"""Compute cost of the stored evidence from the run ledgers (read-only, CPU only).

Each run tree keeps a ledger (one JSON per line). A training run is a line of kind
"train" (main tree) or "nx_train" (follow-up and confirmatory trees) with the adapter key,
wall-clock seconds "sec" and the peak "vram_gb"; an evaluation cell is a line of kind
"eval" / "nx_eval" with the cell key and "sec". Cell keys name the task set they score:
main-tree "bench__..." cells score all 66 tasks (validation V and test T together), so the
selection step cannot be separated there; confirmatory "cfV__<run key>__<prompt>" cells score
V only, "cfT__" T only and "cfA__" all 66. The selection step of a confirmatory tree is
therefore the cfV cells plus the training runs they score.

Per model and body of evidence (main, confirm, confirm2, and the follow-up tree "next"
that the selection in select_config.json also reads) the script reports the number of
training runs and evaluation cells, training and evaluation seconds, GPU hours
(train + eval seconds / 3600; nothing else ran on the GPU) and the GPU hours of the
selection step. The GPU is read from the pilot driver log, the only file that names it.

Usage (from <root>/actreg_rr): python harness/analysis/cost.py
Writes harness/analysis/cost.{json,md} and paper/manuscript/sections/gen/cost.tex.
"""
from __future__ import annotations

import collections
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
LEDGERS = {"main": os.path.join(ROOT, "runs", "ledger.jsonl"),
           "confirm": os.path.join(ROOT, "runs_confirm", "ledger.jsonl"),
           "confirm2": os.path.join(ROOT, "runs_confirm2", "ledger.jsonl"),
           "next": r"<root>/actreg_rr_locus/runs_next/ledger.jsonl"}
GPU_LOG = os.path.join(ROOT, "runs", "pilot_driver_run1.out")
OUT_JSON = os.path.join(HERE, "cost.json")
OUT_MD = os.path.join(HERE, "cost.md")
OUT_TEX = os.path.join(ROOT, "paper", "manuscript", "sections", "gen", "cost.tex")

MODELS = ["qwen3b", "sc2_3b", "granite3b", "qwen7b"]
MODEL_NAMES = {"qwen3b": "Qwen-3B", "sc2_3b": "StarCoder2-3B",
               "granite3b": "Granite-3B", "qwen7b": "Qwen-7B", "unattributed": "unattributed"}
BODY_NAMES = {"main": "Main study", "next": "Follow-up", "confirm": "Confirmatory",
              "confirm2": "Confirmatory, round 2"}
TRAIN_KINDS = {"train", "nx_train"}
EVAL_KINDS = {"eval", "nx_eval"}
NO_SELECTION = "V is scored inside the 66-task cells; not separable"


# ----------------------------------------------------------------------------- parsing
def read_ledger(path: str) -> list:
    """All JSON lines of a ledger, in file order."""
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def model_of(entry: dict) -> str:
    """Model a ledger line belongs to, from its 'model' field or its key."""
    if entry.get("model") in MODELS:
        return entry["model"]
    toks = entry.get("key", "").split("__")
    if toks[0] in MODELS:                       # main-tree training key
        return toks[0]
    if toks[0] == "nx" and len(toks) > 1:       # follow-up / confirmatory training key
        return toks[1]
    if len(toks) > 2 and toks[1] == "nx":       # cfV__nx__<model>__..., nxbench__nx__...
        return toks[2]
    if len(toks) > 1 and toks[1].startswith("base-"):
        return toks[1][5:]
    if len(toks) > 1 and toks[1] in MODELS:     # dev__<model>__...
        return toks[1]
    return "unattributed"


def eval_class(key: str) -> str:
    """Task set a cell scores: V, T, A (all 66) or dev."""
    pre = key.split("__")[0]
    return {"cfV": "V", "cfT": "T", "cfA": "A", "bench": "A", "nxbench": "A",
            "dev": "dev"}.get(pre, "other")


def run_key_of_cell(key: str) -> str:
    """Training key a confirmatory cell scores (cfX__<run key>__<prompt>)."""
    return key.split("__", 1)[1].rsplit("__", 1)[0]


def gpu_name(path: str = GPU_LOG) -> dict:
    """GPU named by the pilot driver's preflight line '[ok] CUDA <name>'; else unknown."""
    if not os.path.exists(path):
        return {"name": "unknown", "source": path, "line": None}
    with open(path, encoding="utf-8", errors="replace") as fh:
        for i, line in enumerate(fh, 1):
            if "CUDA" in line and "[ok]" in line:
                return {"name": line.split("CUDA", 1)[1].strip(), "source": path, "line": i}
    return {"name": "unknown", "source": path, "line": None}


# ----------------------------------------------------------------------------- summary
def _empty() -> dict:
    return {"n_train": 0, "n_eval": 0, "n_eval_by_set": collections.Counter(),
            "train_sec": 0.0, "eval_sec": 0.0, "vram_gb_max": 0.0,
            "sel_n_train": 0, "sel_n_eval": 0, "sel_train_sec": 0.0, "sel_eval_sec": 0.0}


def summarize_ledger(entries: list) -> dict:
    """Per-model cost of one ledger plus an 'all' row; smoke lines are counted, not summed."""
    per: dict = collections.defaultdict(_empty)
    v_runs: dict = collections.defaultdict(set)
    n_smoke = 0
    kinds = collections.Counter(e.get("kind") for e in entries)
    for e in entries:
        if e.get("smoke"):
            n_smoke += 1
            continue
        m = model_of(e)
        if e["kind"] in TRAIN_KINDS:
            per[m]["n_train"] += 1
            per[m]["train_sec"] += float(e["sec"])
            per[m]["vram_gb_max"] = max(per[m]["vram_gb_max"], float(e.get("vram_gb", 0)))
        elif e["kind"] in EVAL_KINDS:
            cls = eval_class(e["key"])
            per[m]["n_eval"] += 1
            per[m]["eval_sec"] += float(e["sec"])
            per[m]["n_eval_by_set"][cls] += 1
            if cls == "V":
                per[m]["sel_n_eval"] += 1
                per[m]["sel_eval_sec"] += float(e["sec"])
                v_runs[m].add(run_key_of_cell(e["key"]))
    for e in entries:
        if e["kind"] in TRAIN_KINDS and not e.get("smoke"):
            m = model_of(e)
            if e["key"] in v_runs[m]:
                per[m]["sel_n_train"] += 1
                per[m]["sel_train_sec"] += float(e["sec"])
    return {"kinds": dict(kinds), "n_smoke_skipped": n_smoke,
            "models": {m: finish(per[m]) for m in per}, "all": finish(total(per.values()))}


def total(rows) -> dict:
    out = _empty()
    for r in rows:
        for k, v in r.items():
            if k == "n_eval_by_set":
                out[k].update(v)
            elif k == "vram_gb_max":
                out[k] = max(out[k], v)
            else:
                out[k] += v
    return out


def finish(r: dict) -> dict:
    """Derived hours; the selection step is NaN where V is not scored separately."""
    out = dict(r)
    out["n_eval_by_set"] = dict(r["n_eval_by_set"])
    out["train_h"] = r["train_sec"] / 3600
    out["eval_h"] = r["eval_sec"] / 3600
    out["gpu_h"] = out["train_h"] + out["eval_h"]
    if r["sel_n_eval"]:
        out["selection_h"] = (r["sel_train_sec"] + r["sel_eval_sec"]) / 3600
        out["selection_note"] = "cfV cells and the training runs they score"
    else:
        out["selection_h"] = float("nan")
        out["selection_note"] = NO_SELECTION
    return out


# ----------------------------------------------------------------------------- outputs
def fmt(x: float, nd: int = 1) -> str:
    return "NaN" if x != x else "%.*f" % (nd, x)


def tex_rows(res: dict) -> str:
    """One row per model x body (bodies with no runs of the model are skipped)."""
    lines = []
    bodies = list(LEDGERS)
    for i, m in enumerate(MODELS):
        first = True
        for b in bodies:
            r = res["bodies"][b]["models"].get(m)
            if r is None:
                continue
            head = MODEL_NAMES[m] if first else ""
            first = False
            sel = "--" if r["selection_h"] != r["selection_h"] else fmt(r["selection_h"])
            lines.append("%s & %s & %d & %d & %s & %s & %s & %s \\\\" % (
                head, BODY_NAMES[b], r["n_train"], r["n_eval"], fmt(r["train_h"]),
                fmt(r["eval_h"]), fmt(r["gpu_h"]), sel))
        lines.append(r"\midrule" if i < len(MODELS) - 1 else r"\bottomrule")
    return "\n".join(lines) + "\n"


def md_lines(res: dict) -> list:
    L = ["# Compute cost of the stored evidence", "",
         "Command: `%s` (run from `%s`)" % (res["command"], ROOT), "",
         "Inputs (read-only): " + "; ".join("%s: `%s` (%d lines, kinds %s, %d smoke lines "
                                            "skipped)" % (
             b, LEDGERS[b], res["bodies"][b]["n_lines"], json.dumps(res["bodies"][b]["kinds"]),
             res["bodies"][b]["n_smoke_skipped"]) for b in LEDGERS) + ".",
         "GPU: %s (from `%s`, line %s)." % (res["gpu"]["name"], res["gpu"]["source"],
                                            res["gpu"]["line"]),
         "GPU hours = (training seconds + evaluation seconds) / 3600 of the non-smoke "
         "training and evaluation ledger lines only; preflight checks, runs aborted with a "
         "non-finite loss (no 'sec' recorded) and anything not ledgered are not counted. "
         "Selection hours = cfV cells + the training runs they score (confirmatory trees); "
         "in the main and follow-up trees V is scored inside the 66-task cells and the "
         "selection step cannot be separated (NaN). Eval cells by task set: V = validation "
         "only, T = test only, A = all 66, dev = development cells of the main tree. "
         "Lines without a model in their key (next-tree base cells) are 'unattributed'. "
         "Duplicate keys in a ledger are counted as separate runs (see n_duplicate_keys).", "",
         "| model | body | train runs | eval cells (by set) | train h | eval h | GPU h | "
         "selection h | peak VRAM GB |", "|---|---|---|---|---|---|---|---|---|"]
    for b in LEDGERS:
        body = res["bodies"][b]
        for m in list(body["models"]) + ["all"]:
            r = body["all"] if m == "all" else body["models"][m]
            L.append("| %s | %s | %d | %d %s | %s | %s | %s | %s | %s |" % (
                m, b, r["n_train"], r["n_eval"], json.dumps(r["n_eval_by_set"]),
                fmt(r["train_h"], 2), fmt(r["eval_h"], 2), fmt(r["gpu_h"], 2),
                fmt(r["selection_h"], 2), fmt(r["vram_gb_max"])))
    L += ["", "Grand total GPU hours over the four ledgers: %s." % fmt(res["total_gpu_h"], 2),
          "Outputs: `%s`, `%s`, `%s`." % (OUT_JSON, OUT_MD, OUT_TEX)]
    return L


def main() -> None:
    res: dict = {"command": "python harness/analysis/cost.py", "ledgers": LEDGERS,
                 "gpu": gpu_name(), "bodies": {}}
    for b, path in LEDGERS.items():
        entries = read_ledger(path)
        s = summarize_ledger(entries)
        keys = collections.Counter((e.get("kind"), e.get("key")) for e in entries
                                   if e.get("kind") in TRAIN_KINDS | EVAL_KINDS)
        s["n_lines"] = len(entries)
        s["n_duplicate_keys"] = sum(1 for v in keys.values() if v > 1)
        res["bodies"][b] = s
        print(f"{b:9s} {path}: {len(entries)} lines; " + "; ".join(
            f"{m} train {r['n_train']} eval {r['n_eval']} gpu_h {r['gpu_h']:.1f} "
            f"sel_h {fmt(r['selection_h'])}" for m, r in s["models"].items()))
    res["total_gpu_h"] = sum(res["bodies"][b]["all"]["gpu_h"] for b in LEDGERS)
    print("GPU:", res["gpu"]["name"], "| grand total GPU h %.1f" % res["total_gpu_h"])
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(md_lines(res)) + "\n")
    with open(OUT_TEX, "w", encoding="utf-8") as fh:
        fh.write(tex_rows(res))
    print("wrote", OUT_JSON, OUT_MD, OUT_TEX)


if __name__ == "__main__":
    main()
