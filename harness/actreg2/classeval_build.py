"""Build the second, independent held-out bench from ClassEval (Du et al. 2023). Torch-free.

    python -X utf8 -m actreg2.classeval_build            (from harness/)

Reads the ClassEval parquet downloaded to <root>\\bench_data\\classeval (pinned revision, SHA-256
checked), derives Extract-Class tasks in the format of `exec_bench_v3_tasks.json`, keeps a
task only if its ORIGINAL class passes its whole suite twice in the harness sandbox and its
LCOM4 is at least 2, and splits the tasks with a fixed seed into a small SMOKE split and the
HELD-OUT split. The derived tasks (ClassEval code and tests, NC licence) are written next to
the download, outside git; the repository gets only `bench_classeval/manifest.json` (ids,
provenance, hashes, split). See `bench_classeval/BUILD.md` for the method.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import random
import subprocess
from concurrent.futures import ThreadPoolExecutor

from . import classeval_merge as CM
from . import codeutil as U
from . import config as K

DATA_DIR = os.environ.get("CLASSEVAL_DATA", r"<root>\bench_data\classeval")
SOURCE = {
    "dataset": "FudanSELab/ClassEval (Hugging Face)",
    "paper": "Du et al. 2023, ClassEval, arXiv:2308.01861",
    "url": "https://huggingface.co/datasets/FudanSELab/ClassEval",
    "revision": "fef204b34e221f207f47904ee660bb920d4c5d1d",
    "file": "data/test-00000-of-00001-5c45fa6e45572491.parquet",
    "sha256": "ac2f490a8fa0ca63d8b6d166821ca430a382dc04611209e2067a2714cc89df2a",
}
BUILD_SEED = 20261104
SMOKE_PER_KIND = 4          # smoke = 4 natural + 4 merged tasks
TOKEN_CAP = 640             # Qwen2.5-Coder tokens of a task source (prompt + rewrite must fit)
SIZE_MATCHED_CAP = 261      # largest source in exec_bench_v3: the size-matched subset
GEN_CLASSEVAL = 1024        # max_new_tokens for ClassEval tasks (sources are longer than v3's)
TEST_TIMEOUT = 20           # the scorer's default timeout in codeutil.run_behavior_test
ORACLE_RUNS = 2             # an original must pass every run (flaky suites are excluded)
REPO = K.REPO
OUT_DIR = os.path.join(REPO, "bench_classeval")


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_sha(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def load_rows(data_dir: str = DATA_DIR) -> list[dict]:
    """ClassEval rows as plain dicts, after checking the parquet's SHA-256."""
    import pandas as pd
    path = os.path.join(data_dir, SOURCE["file"])
    if file_sha(path) != SOURCE["sha256"]:
        raise SystemExit("REFUSING TO BUILD: %s differs from the pinned SHA-256" % path)
    df = pd.read_parquet(path)
    rows = []
    for r in df.to_dict("records"):
        r["test_classes"] = list(r.get("test_classes") if r.get("test_classes") is not None
                                 else [])
        rows.append(r)
    return rows


def oracle(source: str, test: str, runs: int = ORACLE_RUNS) -> tuple[bool, str]:
    """The original passes its suite on every run. Returns (ok, last error)."""
    for _ in range(runs):
        res = U.run_behavior_test(source, test, timeout=TEST_TIMEOUT)
        if not res["pass"]:
            return False, res.get("error", "") or "fail"
    return True, ""


def _stateful(source: str) -> int:
    tree = ast.parse(source)
    cls = max((c for c in ast.walk(tree) if isinstance(c, ast.ClassDef)),
              key=lambda c: sum(isinstance(n, ast.FunctionDef) for n in c.body))
    return sum(1 for c in U._metric.class_method_components(cls) if c.attrs)


def make_task(tid: str, kind: str, entry: str, provenance: list, source: str, test: str,
              n_tok: int) -> dict:
    """A task in exec_bench_v3's format plus the ClassEval-specific fields."""
    n_methods = sum(len(c) for c in [[n for n in cl.body if isinstance(n, ast.FunctionDef)
                                      and n.name != "__init__"]
                                     for cl in ast.walk(ast.parse(source))
                                     if isinstance(cl, ast.ClassDef)])
    return {"id": tid, "name": tid, "entry": entry, "domain": "classeval",
            "provenance": provenance, "difficulty": "classeval_" + kind, "kind": kind,
            "clusters_lcom4": int(U.lcom4(source)), "stateful_components": _stateful(source),
            "n_methods": n_methods, "src_tokens": n_tok,
            "size_matched": n_tok <= SIZE_MATCHED_CAP, "source": source, "test": test}


def _check_natural(row: dict, count_tokens) -> tuple[dict | None, str]:
    source, test = CM.natural_task_parts(row)
    n_tok = count_tokens(source)
    if n_tok > TOKEN_CAP:
        return None, "source has %d tokens > cap %d" % (n_tok, TOKEN_CAP)
    ok, err = oracle(source, test)
    if not ok:
        return None, "original fails its own suite: %s" % err[:160]
    tid = "ce_nat_%s" % row["task_id"].split("_")[-1]
    return make_task(tid, "natural", row["class_name"], [row["task_id"]], source, test,
                     n_tok), ""


def _check_single(row: dict, info: CM.ClassInfo, count_tokens) -> str:
    """'' if a cohesive class may enter the merge pool, else the reason it may not."""
    if info.reason:
        return info.reason
    if count_tokens(row["solution_code"]) > TOKEN_CAP:
        return "source longer than the cap on its own"
    ok, err = oracle(*CM.natural_task_parts(row))
    return "" if ok else "original fails its own suite: %s" % err[:160]


def try_merge(a: CM.ClassInfo, b: CM.ClassInfo, count_tokens) -> tuple[dict | None, str]:
    """One merged task from A and B, or the reason the pair is rejected."""
    why = CM.collision(a, b)
    if why:
        return None, why
    name = a.name + b.name
    source = CM.merged_source(a, b, name)
    n_tok = count_tokens(source)
    if n_tok > TOKEN_CAP:
        return None, "merged source has %d tokens > cap" % n_tok
    if U.lcom4(source) < 2:
        return None, "merged LCOM4 < 2"
    test, err = CM.merged_test(a, b, name)
    if err:
        return None, err
    ok, err = oracle(source, test)
    if not ok:
        return None, "merged original fails the union suite: %s" % err[:160]
    tid = "ce_mrg_%s_%s" % (a.task_id.split("_")[-1], b.task_id.split("_")[-1])
    return make_task(tid, "merged", name, [a.task_id, b.task_id], source, test, n_tok), ""


def _unpaired_reason(tid: str, attempts: list) -> str:
    mine = [a["reason"].split(":")[0] for a in attempts if tid in a["pair"]]
    if not mine:
        return "cohesive (LCOM4 = 1), unpaired: no partner left to try"
    top = max(set(mine), key=mine.count)
    return ("cohesive (LCOM4 = 1), unpaired: %d pair attempts rejected, most often '%s'"
            % (len(mine), top))


def pair_pool(pool: list, count_tokens, seed: int = BUILD_SEED) -> tuple[list, dict, list]:
    """Seeded greedy pairing: each class joins at most one merged task.

    Classes are shuffled with `seed`; each unpaired class is offered, in that order, to the
    later unpaired classes until a pair passes every check. Returns (tasks, unpaired class
    id -> reason, rejected pair attempts)."""
    order = sorted(pool, key=lambda i: i.task_id)
    random.Random(seed).shuffle(order)
    used, tasks, attempts = set(), [], []
    for i, a in enumerate(order):
        if a.task_id in used:
            continue
        for b in order[i + 1:]:
            if b.task_id in used:
                continue
            task, why = try_merge(a, b, count_tokens)
            if task is None:
                attempts.append({"pair": [a.task_id, b.task_id], "reason": why})
                continue
            used |= {a.task_id, b.task_id}
            tasks.append(task)
            break
    unpaired = {c.task_id: _unpaired_reason(c.task_id, attempts)
                for c in order if c.task_id not in used}
    return tasks, unpaired, attempts


def split(tasks: list, seed: int = BUILD_SEED, per_kind: int = SMOKE_PER_KIND) -> dict:
    """{task id: 'smoke' | 'heldout'}; smoke = `per_kind` seeded draws from each kind."""
    out = {}
    rng = random.Random(seed)
    for kind in ("natural", "merged"):
        ids = sorted(t["id"] for t in tasks if t["kind"] == kind)
        rng.shuffle(ids)
        for k, tid in enumerate(ids):
            out[tid] = "smoke" if k < per_kind else "heldout"
    return out


def build(rows: list, count_tokens, workers: int = 8) -> tuple[list, dict, list]:
    """(tasks, excluded ClassEval id -> reason, rejected pair attempts)."""
    excluded, natural_rows, pool_rows = {}, [], []
    for r in rows:
        l4 = U.lcom4(r["solution_code"])
        (natural_rows if l4 >= 2 else pool_rows).append(r)
    with ThreadPoolExecutor(workers) as ex:
        nat = list(ex.map(lambda r: _check_natural(r, count_tokens), natural_rows))
        infos = [CM.parse_row(r) for r in pool_rows]
        single = list(ex.map(lambda ri: _check_single(ri[0], ri[1], count_tokens),
                             zip(pool_rows, infos)))
    tasks = []
    for r, (task, why) in zip(natural_rows, nat):
        if task is None:
            excluded[r["task_id"]] = "natural (LCOM4 >= 2): " + why
        else:
            tasks.append(task)
    pool = []
    for r, info, why in zip(pool_rows, infos, single):
        if why:
            excluded[r["task_id"]] = "cohesive (LCOM4 = 1), not mergeable: " + why
        else:
            pool.append(info)
    merged, unpaired, attempts = pair_pool(pool, count_tokens)
    excluded.update(unpaired)
    return tasks + merged, excluded, attempts


def qwen_token_counter():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(K.MODELS[K.PRIMARY_MODEL]["hf"])
    return lambda s: len(tok(s)["input_ids"])


def git_head() -> str:
    try:
        return subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True,
                              text=True, timeout=20).stdout.strip()
    except Exception:
        return "unknown"


def manifest(tasks: list, splits: dict, excluded: dict, attempts: list, tasks_path: str) -> dict:
    rows = [{"id": t["id"], "kind": t["kind"], "entry": t["entry"],
             "provenance": t["provenance"], "split": splits[t["id"]],
             "clusters_lcom4": t["clusters_lcom4"], "stateful_components":
             t["stateful_components"], "n_methods": t["n_methods"],
             "src_tokens": t["src_tokens"], "size_matched": t["size_matched"],
             "source_sha256": sha(t["source"]), "test_sha256": sha(t["test"])}
            for t in sorted(tasks, key=lambda t: t["id"])]
    count = {s: {k: sum(1 for r in rows if r["split"] == s and r["kind"] == k)
                 for k in ("natural", "merged")} for s in ("smoke", "heldout")}
    return {"bench": "classeval_extract_v1", "source": SOURCE,
            "licence": "ClassEval data: CC BY-NC 4.0 per the task brief (the HF card says MIT); "
                       "derived tasks are NOT in git, see LICENCE.md",
            "build": {"seed": BUILD_SEED, "token_cap": TOKEN_CAP, "tokenizer":
                      K.MODELS[K.PRIMARY_MODEL]["hf"], "size_matched_cap": SIZE_MATCHED_CAP,
                      "gen_max_new": GEN_CLASSEVAL, "test_timeout": TEST_TIMEOUT,
                      "oracle_runs": ORACLE_RUNS, "code_commit": git_head(),
                      "tasks_file": tasks_path, "tasks_file_sha256": file_sha(tasks_path)},
            "counts": count, "n_tasks": len(rows), "tasks": rows,
            "excluded_classeval": dict(sorted(excluded.items())),
            "n_pair_attempts_rejected": len(attempts)}


def load_split(split_name: str, data_dir: str = DATA_DIR) -> tuple[list, dict]:
    """Tasks of one split, each checked against the manifest hashes. Returns (tasks, manifest)."""
    with open(os.path.join(OUT_DIR, "manifest.json"), encoding="utf-8") as f:
        man = json.load(f)
    path = man["build"]["tasks_file"]
    if file_sha(path) != man["build"]["tasks_file_sha256"]:
        raise SystemExit("REFUSING: derived tasks file differs from the manifest")
    with open(path, encoding="utf-8") as f:
        tasks = {t["id"]: t for t in json.load(f)}
    out = []
    for r in man["tasks"]:
        if r["split"] != split_name:
            continue
        t = tasks[r["id"]]
        if sha(t["source"]) != r["source_sha256"] or sha(t["test"]) != r["test_sha256"]:
            raise SystemExit("REFUSING: task %s differs from the manifest" % r["id"])
        out.append(t)
    return out, man


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=DATA_DIR)
    args = ap.parse_args()
    rows = load_rows(args.data)
    tasks, excluded, attempts = build(rows, qwen_token_counter())
    splits = split(tasks)
    derived = os.path.join(args.data, "derived")
    os.makedirs(derived, exist_ok=True)
    tasks_path = os.path.join(derived, "classeval_extract_v1_tasks.json")
    with open(tasks_path, "w", encoding="utf-8") as f:
        json.dump(sorted(tasks, key=lambda t: t["id"]), f, indent=1)
    with open(os.path.join(derived, "pair_attempts.json"), "w", encoding="utf-8") as f:
        json.dump(attempts, f, indent=1)
    os.makedirs(OUT_DIR, exist_ok=True)
    man = manifest(tasks, splits, excluded, attempts, tasks_path)
    with open(os.path.join(OUT_DIR, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(man, f, indent=1)
    print(json.dumps({"counts": man["counts"], "n_excluded": len(excluded),
                      "n_pair_attempts_rejected": len(attempts)}, indent=1))


if __name__ == "__main__":
    main()
