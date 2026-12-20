"""K-A integrity audit of the frozen extractor (`codeutil.extract_code`). CPU only, read-only.

    python -X utf8 -m actreg2.gap_extract_audit            (from harness/)

The quirk: when a model writes unfenced code followed by stray ``` markers, the frozen regex
matches the (empty) text between two markers; "" parses, so `extract_code` returns "" and the
record is scored unparseable / failing. The papers keep the frozen rule. This module measures
how much the quirk can matter:

1. scans EVERY stored generation record of the run trees (ROOTS; never written) and counts,
   by study / model / approach / prompt, the records whose stored extraction is empty (the
   quirk's signature: every record it hit has gen == "") or parses without a class (a related
   pattern: the first fenced block is an example or a test, not the class);
2. checks whether the raw model text is stored. The run trees keep only the EXTRACTED code
   (`scoring.score_generation` returns "gen" = extract_code(text); the raw text is dropped), so
   a flagged record cannot be re-extracted from what is stored: its count is an upper bound on
   the records the quirk hit, not a confirmed count;
3. re-scores, with the same scoring code and an alternative extractor (`alt_extract`), every
   stored record that does keep its raw text (the ClassEval SMOKE split's records, which store
   "text"; the held-out split is never touched), to show what the quirk does where it can be
   seen.

The impact of step 1's counts on the headline numbers is bounded in `gap_extract_bounds`.
Outputs go to runs_gap/extract_audit/ (scan.json, smoke_rescore.json; the report is written by
gap_extract_bounds).
"""
from __future__ import annotations

import collections
import contextlib
import glob
import json
import os
import re
from typing import Callable, Iterator

from . import codeutil as U
from . import config as K

ROOTS = {"runs": os.path.join(K.REPO, "runs"),
         "runs_confirm": os.path.join(K.REPO, "runs_confirm"),
         "runs_confirm2": os.path.join(K.REPO, "runs_confirm2"),
         "runs_s1b": os.path.join(K.REPO, "runs_s1b"),
         "runs_factors": os.path.join(K.REPO, "runs_factors"),
         "runs_next": os.environ.get("ACTREG_RR_NEXT", r"<root>\actreg_rr_locus\runs_next")}
OUT_DIR = os.path.join(K.REPO, "runs_gap", "extract_audit")
SMOKE_GLOB = os.path.join(K.REPO, "bench_classeval", "smoke", "smoke_*.json")
SHORT = 40                       # a non-empty extraction this short is reported as "short"
_FENCE = re.compile(r"```(?:python|py)?[ \t]*\n?(.*?)```", re.DOTALL)
_MARK = re.compile(r"```(?:python|py)?")
FROZEN_EXTRACT = U.extract_code   # bound at import, so a patched module never recurses


# =========================================================================== alternative extractor
def has_class(code: str) -> bool:
    """Non-empty, parses, and defines at least one class (the scoreable condition)."""
    return bool(code.strip()) and U.parses(code) and bool(U.lcom4_per_class(code))


def candidates(text: str) -> list[str]:
    """Fence-free texts in which the class may sit: each fenced block's content in order, the
    text before the first fence marker, and the whole text with every fence marker removed."""
    out = [m.group(1) for m in _FENCE.finditer(text)]
    first = text.find("```")
    if first > 0:
        out.append(text[:first])
    out.append(_MARK.sub("\n", text))
    return [c for c in out if c.strip()]


def alt_extract(text: str) -> str:
    """The frozen extraction when it yields a class; otherwise the first candidate from which
    the frozen extractor (on fence-free text: top-level blocks, then the longest parsing
    prefix) yields a class; otherwise the frozen extraction unchanged. It therefore differs
    from `extract_code` only on records the frozen rule leaves without a class."""
    frozen = FROZEN_EXTRACT(text)
    if has_class(frozen):
        return frozen
    for cand in candidates(text):
        code = FROZEN_EXTRACT(cand)
        if has_class(code):
            return code
    return frozen


@contextlib.contextmanager
def extractor(fn: Callable[[str], str]) -> Iterator[None]:
    """Run `scoring.score_generation` with `fn` in place of codeutil.extract_code (the scoring
    code itself is unchanged; it looks the extractor up on the codeutil module)."""
    saved = U.extract_code
    U.extract_code = fn
    try:
        yield
    finally:
        U.extract_code = saved


# =========================================================================== scanning
def iter_cells(root: str) -> Iterator[tuple[str, dict]]:
    """(path, cell object) of every JSON under root that holds a list of records."""
    for dp, _, files in os.walk(root):
        for f in sorted(files):
            if not f.endswith(".json"):
                continue
            p = os.path.join(dp, f)
            try:
                with open(p, encoding="utf-8") as fh:
                    obj = json.load(fh)
            except (OSError, ValueError):
                continue
            if isinstance(obj, dict) and isinstance(obj.get("recs"), list):
                yield p, obj


def flag(rec: dict) -> str:
    """'empty' (the quirk's signature), 'noclass' (parses, no class), 'short' (non-empty, at
    most SHORT characters, unscoreable), 'unparseable' (non-empty, does not parse) or 'ok'."""
    gen = rec.get("gen") or ""
    if not gen.strip():
        return "empty"
    if rec.get("scoreable"):
        return "ok"
    if len(gen.strip()) <= SHORT:
        return "short"
    if rec.get("parses"):
        return "noclass"
    return "unparseable"


def approach(arm: str) -> str:
    """Arm without seed and learning rate (the grouping of the report)."""
    a = re.sub(r"__s\d+$", "", str(arm))
    return re.sub(r"__lr[0-9.e-]+", "", a)


def lr_of(arm: str) -> float | None:
    m = re.search(r"__lr([0-9.e-]+?)(?:__|$)", str(arm))
    return float(m.group(1)) if m else None


def cell_key(study: str, root: str, path: str, obj: dict) -> dict:
    job = (obj.get("meta") or {}).get("job") or {}
    arm = job.get("arm") or job.get("key") or os.path.basename(path)
    return {"study": study, "model": job.get("model"), "approach": approach(arm),
            "lr": lr_of(arm), "prompt": job.get("prompt"),
            "smoke": bool((obj.get("meta") or {}).get("smoke")
                          or (obj.get("meta") or {}).get("gpu_smoke")),
            "file": os.path.join(os.path.basename(root), os.path.relpath(path, root))}


def scan(roots: dict | None = None) -> dict:
    """Counts of flagged records per (study, model, approach, prompt), totals per study, the
    raw-text availability, and one row per cell that has any empty extraction."""
    roots = roots or ROOTS
    groups: dict = collections.defaultdict(collections.Counter)
    per_study: dict = collections.defaultdict(collections.Counter)
    cells = []
    for study, root in roots.items():
        for path, obj in iter_cells(root):
            k = cell_key(study, root, path, obj)
            c = collections.Counter(flag(r) for r in obj["recs"])
            c["n"] = len(obj["recs"])
            c["raw_text"] = sum(1 for r in obj["recs"] if "text" in r)
            c["cells"] = 1
            gk = (study, k["model"], k["approach"], k["prompt"])
            groups[gk].update(c)
            per_study[study].update(c)
            if c["empty"]:
                cells.append({**k, "n": c["n"], "empty": c["empty"],
                              "empty_ids": [r["id"] for r in obj["recs"]
                                            if flag(r) == "empty"]})
    rows = [{"study": s, "model": m, "approach": a, "prompt": p, **dict(c)}
            for (s, m, a, p), c in sorted(groups.items(), key=lambda kv: str(kv[0]))]
    return {"roots": roots, "per_study": {s: dict(c) for s, c in per_study.items()},
            "groups": rows, "cells_with_empty": cells}


# =========================================================================== smoke re-score
def smoke_tasks() -> dict:
    """Smoke-split tasks by id (hash-checked by classeval_build; held-out refused)."""
    from . import classeval_build as CB
    tasks, man = CB.load_split("smoke")
    held = {r["id"] for r in man["tasks"] if r["split"] == "heldout"}
    if any(t["id"] in held for t in tasks):
        raise SystemExit("REFUSING: the smoke split contains a held-out task")
    return {t["id"]: t for t in tasks}


def rescore(rec: dict, task: dict) -> dict:
    """The record re-scored from its raw text with the frozen and the alternative extractor."""
    from .scoring import score_generation
    args = (rec["text"], task["source"], rec["prim_before"], rec["mean_before"], task["test"])
    frozen = score_generation(*args)
    with extractor(alt_extract):
        alt = score_generation(*args)
    keep = ("parses", "scoreable", "test_pass", "joint", "mean_red")
    return {"id": rec["id"], "prompt": rec.get("prompt"), "flag_frozen": flag(frozen),
            "frozen": {k: frozen[k] for k in keep}, "alt": {k: alt[k] for k in keep},
            "stored_matches_frozen": frozen["gen"] == rec.get("gen"),
            "changed": frozen["gen"] != alt["gen"], "alt_gen_chars": len(alt["gen"])}


def smoke_rescore(pattern: str = SMOKE_GLOB) -> dict:
    files = sorted(glob.glob(pattern))
    if not files:
        return {"files": [], "records": []}
    tasks = smoke_tasks()
    out = []
    for f in files:
        with open(f, encoding="utf-8") as fh:
            obj = json.load(fh)
        for r in obj.get("records", []):
            if "text" in r and r["id"] in tasks:
                out.append({"file": os.path.relpath(f, K.REPO), "model": obj.get("model"),
                            **rescore(r, tasks[r["id"]])})
    return {"files": [os.path.relpath(f, K.REPO) for f in files], "records": out}


def write_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, default=str)
    os.replace(tmp, path)


def main(argv: list | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=OUT_DIR)
    a = ap.parse_args(argv)
    res = scan()
    write_json(os.path.join(a.out, "scan.json"), res)
    for s, c in res["per_study"].items():
        print("%-14s records %7d empty %5d noclass %4d short %4d raw_text %d" % (
            s, c["n"], c.get("empty", 0), c.get("noclass", 0), c.get("short", 0),
            c.get("raw_text", 0)))
    sm = smoke_rescore()
    write_json(os.path.join(a.out, "smoke_rescore.json"), sm)
    print("smoke records re-scored: %d, changed by the alternative extractor: %d" % (
        len(sm["records"]), sum(r["changed"] for r in sm["records"])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
