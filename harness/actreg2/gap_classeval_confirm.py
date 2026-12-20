"""G1: confirmatory scoring of stored adapters (Papers K and C) on the ClassEval-derived tasks.

    cd <root>/actreg_rr/harness
    python -X utf8 -m actreg2.gap_classeval_confirm --plan                     # units, counts (CPU)
    python -X utf8 -m actreg2.gap_classeval_confirm --split smoke --subset timing   # dry run (GPU)
    python -X utf8 -m actreg2.gap_classeval_confirm --split heldout --detach  # the study (GPU)

Design: runs_gap/classeval/DESIGN.md (frozen, tag DESIGN_TAG). Units (one cell = one adapter or
base model under one prompt, over every task of the split) in phase order: 1 base models, 2 Paper C
corpus-test adapters, 3 Paper K tier A (joint-win objective and lowest-safe-lr picks), 4 Paper K
tier B (the other criteria's picks). The frozen run uses the TRIMMED scope (plan.scoped: Qwen-3B,
neutral prompt, the K-headline picks of its differing groups, 31 cells); --scope full is the
whole plan (296 cells) and is refused on the held-out split. --scope kfull is the Paper K
extension of ADDENDUM_full.md (gap_classeval_full: all four models, 46 cells of which 19 are the
stored trimmed run's), allowed on the held-out split only under its own tag; its log and ledger
are heldout/run_full.log and ledger_full.jsonl.
Generation is the harness's: pinned greedy decoding of the frozen revision, harness batch size,
the frozen v3 prompts, CB.GEN_CLASSEVAL new tokens; scoring is `scoring.score_generation`.
Adapters are read only (sha256 against their sidecar, trained under the frozen design). Records
with the model text (ClassEval-derived, NC licence) go to REC_ROOT on E:; the repository gets only
the log, the ledger of cell means and the report. The held-out split is refused unless the design
tag exists and the frozen files are unchanged since it. Resumable: a cell whose record exists is
skipped. GPU lock: mkdir <root>\\gpu_lock (retry every LOCK_RETRY_S), owner.txt, released at the end.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

from . import config as K
from . import gap_classeval_full as FULL
from .gap_classeval_plan import (FROZEN_FILES, GEN, GEN_BS, OUT_ROOT, REC_ROOT, Unit, check_heldout_allowed,
                                 check_write, git, load_tasks, open_adapter, plan, scoped, timing_subset)

LOCK_DIR, LOCK_RETRY_S = r"<root>\gpu_lock", 180
SCORE_WORKERS = 4


# =========================================================================== running
class Log:
    def __init__(self, path: str):
        self.path = check_write(path)
        os.makedirs(os.path.dirname(path), exist_ok=True)

    def __call__(self, msg: str) -> None:
        line = "[%s] %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg)
        print(line, flush=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def rec_path(run_name: str, u: Unit) -> str:
    return check_write(os.path.join(REC_ROOT, run_name, u.model, "%s__%s.json" % (u.arm, u.prompt)))


def generate_with_ids(tok, model, prompts: list, max_new: int, expected: dict | None) -> tuple[list, list]:
    """`modeling.generate_batch` step for step (decoding guard, prompt-length refusal, left padding,
    the pinned generation config, special tokens skipped in the text), also returning the generated
    token ids of each row (padding after the end of a row removed), for the 448-token sensitivity."""
    import torch
    from .modeling import PromptTooLong, assert_decoding_pinned
    assert_decoding_pinned(model, expected)
    lens = [len(tok(p)["input_ids"]) for p in prompts]
    if max(lens) > K.MAX_TOK:
        raise PromptTooLong("prompt of %d tokens exceeds max_len %d" % (max(lens), K.MAX_TOK))
    old = tok.padding_side
    tok.padding_side = "left"
    try:
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True,
                  max_length=K.MAX_TOK).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new, generation_config=model.generation_config)
        n = enc["input_ids"].shape[1]
        gen = out[:, n:].tolist()
        pad = model.generation_config.pad_token_id
        ids = [row[:max([i + 1 for i, t in enumerate(row) if t != pad] or [0])] for row in gen]
        return [tok.decode(out[i, n:], skip_special_tokens=True) for i in range(len(prompts))], ids
    finally:
        tok.padding_side = old


class Runner:
    """Holds one model at a time; scores units of a split into REC_ROOT and the repo ledger."""

    def __init__(self, split: str, tasks: list, log: Log, out_dir: str, run_name: str | None = None):
        from . import bench
        from . import design as D
        from . import store as S
        self.split, self.tasks, self.log, self.out_dir = split, tasks, log, out_dir
        self.run_name = run_name or split
        self.frozen = D.load_frozen(required=True)
        self.frozen_sha = S.sha(self.frozen)
        self.prompts = bench.load_prompts()
        self.model_key = self.tok = self.model = None
        self.pool = ThreadPoolExecutor(SCORE_WORKERS)
        self.ledger_name = "ledger.jsonl"

    def use(self, m: str) -> None:
        if m == self.model_key:
            return
        import gc
        import torch
        from .modeling import load_model, model_revision
        self.model = self.tok = None
        gc.collect()
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        rev = self.frozen["revisions"][m]
        self.tok, self.model = load_model(m, revision=rev)
        if model_revision(self.model) not in (None, rev):
            raise SystemExit("REFUSING: %s loaded %s, frozen %s" % (m, model_revision(self.model), rev))
        self.model_key, self.bs = m, GEN_BS.get(m, K.MODELS[m]["bs"])
        self.expected = self.frozen["decoding"][m]
        self.ctx = int(getattr(self.model.config, "max_position_embeddings", 10 ** 9))

    def fits(self, u: Unit) -> tuple[list, list]:
        """(tasks kept, ids excluded): a prompt over K.MAX_TOK tokens, or prompt + GEN over the
        model's context, excludes the task for this model in every arm (DESIGN.md)."""
        keep, drop = [], []
        for t in self.tasks:
            n = len(self.tok(self.prompts[u.prompt].format(code=t["source"]))["input_ids"])
            (keep if n <= K.MAX_TOK and n + GEN <= self.ctx else drop).append({**t, "prompt_tokens": n})
        return keep, [t["id"] for t in drop]

    def cell(self, u: Unit) -> dict:
        import contextlib
        import torch
        from .modeling import decoding_snapshot, model_revision
        from .scoring import score_generation
        self.use(u.model)
        iv, sha = (None, None) if u.adapter is None else open_adapter(self.model, u, self.frozen_sha)
        tasks, excluded = self.fits(u)
        tmpl, futs, batch_sec, batch_n, t0 = self.prompts[u.prompt], [], [], [], time.time()
        for i in range(0, len(tasks), self.bs):
            chunk, tb = tasks[i:i + self.bs], time.time()
            ctx = iv.active() if iv is not None else contextlib.nullcontext()
            with ctx, torch.no_grad():
                texts, ids = generate_with_ids(self.tok, self.model, [tmpl.format(code=t["source"]) for t in chunk],
                                               GEN, self.expected)
            batch_sec.append(round(time.time() - tb, 1))
            batch_n.append(len(chunk))
            for t, text, row in zip(chunk, texts, ids):
                futs.append((t, text, row, self.pool.submit(
                    score_generation, text, t["source"], t["prim_before"], t["mean_before"], t["test"])))
        recs = []
        for t, text, row, f in futs:
            r = {"id": t["id"], "kind": t["kind"], "entry": t["entry"], "size_matched": t["size_matched"],
                 "prompt_tokens": t["prompt_tokens"], "out_tokens": len(row), "hit_max_new": len(row) >= GEN,
                 **f.result(), "text": text, "out_ids": row}
            r["code_truncated"] = bool(r["hit_max_new"] and not r["parses"])     # DESIGN.md "Outcomes"
            recs.append(r)
        meta = {**asdict(u), "key": u.key, "split": self.split, "n_tasks": len(recs), "excluded": excluded,
                "task_ids": [r["id"] for r in recs], "max_new": GEN, "bs": self.bs,
                "batch_sec": batch_sec, "batch_n": batch_n, "sec": round(time.time() - t0, 1), "adapter_sha256": sha,
                "frozen_sha": self.frozen_sha, "revision": model_revision(self.model),
                "decoding": decoding_snapshot(self.model), "commit": git("rev-parse", "HEAD").stdout.strip()}
        if iv is not None:
            del iv
        return {"meta": meta, "recs": recs}

    def run(self, units: list[Unit], max_hours: float | None) -> int:
        n_done = n_skip = 0
        t_start = time.time()
        for u in units:
            path = rec_path(self.run_name, u)
            if os.path.exists(path):
                n_skip += 1
                continue
            if max_hours is not None and time.time() - t_start > max_hours * 3600:
                self.log("budget of %.2f h reached; stopping cleanly before %s" % (max_hours, u.key))
                return 3
            res = self.cell(u)
            write_json(path, res)
            summ = cell_summary(res)
            append_jsonl(os.path.join(self.out_dir, getattr(self, "ledger_name", "ledger.jsonl")), summ)
            n_done += 1
            self.log("unit %s phase %d pass %d/%d joint %d/%d parses %d/%d hit_max %d sec %.0f batches %s "
                     "(%d done, %d skipped)" % (u.key, u.phase, summ["n_pass"], summ["n"], summ["n_joint"],
                                                summ["n"], summ["n_parses"], summ["n"], summ["n_hit_max"],
                                                summ["sec"], summ["batch_sec"], n_done, n_skip))
        self.log("all %d units present: %d scored now, %d already stored" % (len(units), n_done, n_skip))
        return 0


def probe_batch(runner: "Runner", model: str, n: int, log: Log, adapter: Unit | None = None) -> dict:
    """Timing only: one batch of n smoke prompts (the smoke tasks cycled) on the base model or with
    one stored adapter, the study's decoding and budget; the outputs are discarded. Used to choose
    the generation batch size."""
    import contextlib
    import torch
    from .modeling import generate_batch
    runner.use(model)
    iv = open_adapter(runner.model, adapter, runner.frozen_sha)[0] if adapter else None
    tmpl = runner.prompts["neutral"]
    prompts = [tmpl.format(code=runner.tasks[i % len(runner.tasks)]["source"]) for i in range(n)]
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    with iv.active() if iv is not None else contextlib.nullcontext(), torch.no_grad():
        texts = generate_batch(runner.tok, runner.model, prompts, GEN, max_len=K.MAX_TOK,
                               expected_decoding=runner.expected)
    rec = {"kind": "probe", "split": "smoke", "model": model, "family": adapter.family if adapter else "base",
           "batch_n": n, "sec": round(time.time() - t0, 1),
           "peak_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
           "max_out_tokens": max(len(runner.tok(t)["input_ids"]) for t in texts)}
    append_jsonl(os.path.join(runner.out_dir, "probe.jsonl"), rec)
    log("probe %s" % json.dumps(rec))
    return rec


def cell_summary(res: dict) -> dict:
    """The aggregate line of a cell for the repository ledger (no task-level data, no text)."""
    m, rs = res["meta"], res["recs"]
    return {"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "key": m["key"], "split": m["split"],
            "phase": m["phase"], "paper": m["paper"], "model": m["model"], "family": m["family"],
            "prompt": m["prompt"], "n": len(rs), "n_excluded": len(m["excluded"]),
            "n_pass": sum(r["test_pass"] for r in rs), "n_joint": sum(r["joint"] for r in rs),
            "n_parses": sum(r["parses"] for r in rs), "n_hit_max": sum(r["hit_max_new"] for r in rs),
            "n_code_truncated": sum(r.get("code_truncated", False) for r in rs),
            "sec": m["sec"], "batch_sec": m["batch_sec"], "batch_n": m["batch_n"], "bs": m["bs"]}


def write_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def append_jsonl(path: str, rec: dict) -> None:
    check_write(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


# =========================================================================== estimate
def estimate(units: list[Unit], ledger: str, n_tasks: int, load_sec: float = 60.0) -> dict:
    """GPU hours of `units` on `n_tasks` tasks from a dry-run ledger. Per (model, family) the
    longest batch of each measured cell gives seconds per batch (`lower`: batch time independent
    of batch size) and seconds per batch slot (`upper`: time linear in the batch size, scaled to
    the harness batch size). A cell is ceil(n_tasks / bs) batches; one model load per (phase,
    model, prompt) block. Scoring runs in threads while the GPU generates (not counted)."""
    per: dict = {}
    for line in open(ledger, encoding="utf-8"):
        r = json.loads(line)
        if r["n"] >= 1 and r["split"] == "smoke":
            i = max(range(len(r["batch_sec"])), key=lambda j: r["batch_sec"][j])
            per.setdefault((r["model"], r["family"]), []).append(
                (r["batch_sec"][i], r["batch_sec"][i] * r["bs"] / r["batch_n"][i]))
    est = {}
    for bound, j in (("lower", 0), ("upper", 1)):
        est[bound] = _estimate(units, {k: sum(x[j] for x in v) / len(v) for k, v in per.items()},
                               n_tasks, load_sec, ledger)
    return est


def _estimate(units: list[Unit], sec_b: dict, n_tasks: int, load_sec: float, ledger: str) -> dict:
    fam_fallback = {"F1x3": "F1"}
    out: dict = {}
    for u in units:
        s = sec_b.get((u.model, u.family)) or sec_b.get((u.model, fam_fallback.get(u.family, "F1")))
        if s is None:
            raise SystemExit("no timing for %s / %s in %s" % (u.model, u.family, ledger))
        nb = math.ceil(n_tasks / GEN_BS.get(u.model, K.MODELS[u.model]["bs"]))
        o = out.setdefault(u.phase, {"cells": 0, "generations": 0, "sec": 0.0})
        o["cells"] += 1
        o["generations"] += n_tasks
        o["sec"] += nb * s
    loads = len({(u.phase, u.model, u.prompt) for u in units}) * load_sec
    total = sum(o["sec"] for o in out.values()) + loads
    return {"per_phase": {p: {**o, "gpu_hours": round(o["sec"] / 3600, 2)} for p, o in sorted(out.items())},
            "full_batch_sec": {"%s/%s" % k: round(v, 1) for k, v in sorted(sec_b.items())},
            "model_load_hours": round(loads / 3600, 2), "gpu_hours": round(total / 3600, 2),
            "n_tasks": n_tasks}


# =========================================================================== lock, main
def acquire_lock(log: Log, purpose: str) -> None:
    while True:
        try:
            os.mkdir(LOCK_DIR)
            break
        except FileExistsError:
            log("GPU lock %s held; retry in %d s" % (LOCK_DIR, LOCK_RETRY_S))
            time.sleep(LOCK_RETRY_S)
    with open(os.path.join(LOCK_DIR, "owner.txt"), "w", encoding="utf-8") as f:
        f.write("pid %d\n%s\nsince %s\n" % (os.getpid(), purpose, time.strftime("%Y-%m-%d %H:%M:%S")))
    log("GPU lock acquired (pid %d)" % os.getpid())


def release_lock(log: Log) -> None:
    owner = os.path.join(LOCK_DIR, "owner.txt")
    if os.path.exists(owner) and ("pid %d\n" % os.getpid()) in open(owner, encoding="utf-8").read():
        os.remove(owner)
        os.rmdir(LOCK_DIR)
        log("GPU lock released")


def environment() -> str:
    import torch
    import transformers
    return "python %s torch %s transformers %s cuda %s gpu %s host %s" % (
        platform.python_version(), torch.__version__, transformers.__version__, torch.cuda.is_available(),
        torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-", platform.node())


def detach(argv: list[str], out_dir: str) -> int:
    """Relaunch this command without --detach as a detached process; output to out_dir."""
    args = [a for a in argv if a != "--detach"]
    os.makedirs(out_dir, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    so = open(os.path.join(out_dir, "stdout_%s.txt" % stamp), "w", encoding="utf-8")
    se = open(os.path.join(out_dir, "stderr_%s.txt" % stamp), "w", encoding="utf-8")
    flags = 0x00000008 | 0x00000200 if os.name == "nt" else 0     # DETACHED_PROCESS | NEW_GROUP
    p = subprocess.Popen([sys.executable, "-X", "utf8", "-m", "actreg2.gap_classeval_confirm", *args],
                         cwd=K.HARNESS, stdout=so, stderr=se, creationflags=flags)
    print("detached pid %d; log %s" % (p.pid, os.path.join(out_dir, "run.log")))
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", choices=("smoke", "heldout"), default="smoke")
    ap.add_argument("--plan", action="store_true", help="print the units and counts, no GPU")
    ap.add_argument("--subset", choices=("all", "timing"), default="all")
    ap.add_argument("--scope", choices=("trimmed", "full", "kfull"), default="trimmed",
                    help="trimmed = the frozen scope of DESIGN.md; full = every pick (not run); "
                         "kfull = the Paper K extension of ADDENDUM_full.md")
    ap.add_argument("--phases", default="1,2,3,4")
    ap.add_argument("--estimate-from", help="dry-run ledger: print the held-out GPU-hour estimate")
    ap.add_argument("--max-hours", type=float)
    ap.add_argument("--detach", action="store_true")
    ap.add_argument("--no-lock", action="store_true", help="tests only")
    ap.add_argument("--probe", help="timing probe on the smoke split: model[@F1|@F2]:n1,n2;... ")
    ap.add_argument("--run-name", help="smoke only: records under REC_ROOT/<name>, outputs under "
                                       "runs_gap/classeval/<name> (default: smoke -> dryrun_smoke)")
    ap.add_argument("--models", help="smoke only: restrict the units to these models")
    a = ap.parse_args(argv)
    if a.run_name and a.split == "heldout":
        raise SystemExit("REFUSING: the held-out run has the fixed name 'heldout'")
    run_name = a.run_name or a.split
    phases = {int(x) for x in a.phases.split(",")}
    units = [u for u in plan() if u.phase in phases]
    if a.scope == "kfull" and a.subset == "timing":
        raise SystemExit("REFUSING: --scope kfull has no timing subset")
    units = (timing_subset(units) if a.subset == "timing" else FULL.kfull(units) if a.scope == "kfull"
             else scoped(units, a.scope))
    if a.models:
        if a.split == "heldout":
            raise SystemExit("REFUSING: the held-out run takes the frozen scope as a whole")
        units = [u for u in units if u.model in a.models.split(",")]
    if a.split == "heldout" and a.scope == "full":
        raise SystemExit("REFUSING: the held-out split runs the frozen trimmed scope or kfull only")
    out_dir = check_write(os.path.join(OUT_ROOT, {"smoke": "dryrun_smoke"}.get(run_name, run_name)))
    if a.plan or a.estimate_from:
        cnt: dict = {}
        for u in units:
            cnt.setdefault("phase %d %s" % (u.phase, u.paper), 0)
            cnt["phase %d %s" % (u.phase, u.paper)] += 1
        res = {"cells": len(units), "per_phase": cnt}
        if a.estimate_from:
            res["estimate_heldout"] = estimate(units, a.estimate_from, n_tasks=41)
        print(json.dumps(res, indent=1))
        return 0
    if a.split == "heldout":
        FULL.check_full_allowed() if a.scope == "kfull" else check_heldout_allowed()
    frozen_files = FULL.FULL_FROZEN if a.scope == "kfull" else FROZEN_FILES
    log_name = FULL.LOG_NAME if a.scope == "kfull" else "run.log"
    if a.detach:
        return detach(argv, out_dir)
    log = Log(os.path.join(out_dir, log_name))
    code, locked = 1, False
    try:
        log("command: %s" % " ".join([sys.executable, "-m", "actreg2.gap_classeval_confirm"] + argv))
        log("commit: %s; dirty frozen files: %s" % (git("rev-parse", "HEAD").stdout.strip(),
                                                    git("status", "--short", "--", *frozen_files).stdout.split()))
        log("env: %s" % environment())
        tasks = load_tasks(a.split)
        log("split %s: %d tasks %s; %d units; records %s" % (a.split, len(tasks), [t["id"] for t in tasks],
                                                            len(units), os.path.join(REC_ROOT, run_name)))
        if not a.no_lock:
            acquire_lock(log, "G1 ClassEval confirm, split %s, subset %s, scope %s" % (a.split, a.subset, a.scope))
            locked = True
        runner = Runner(a.split, tasks, log, out_dir, run_name)
        if a.scope == "kfull":
            runner.ledger_name = FULL.LEDGER_NAME
        if a.probe:
            if a.split != "smoke":
                raise SystemExit("REFUSING: the timing probe runs on the smoke split only")
            for spec in a.probe.split(";"):
                pm, ns = spec.split(":")
                pm, fam = (pm.split("@") + ["base"])[:2]
                ad = None if fam == "base" else next(u for u in scoped(plan()) if u.model == pm
                                                     and u.family == fam)
                for n in ns.split(","):
                    probe_batch(runner, pm, int(n), log, ad)
            code = 0
        else:
            code = runner.run(units, a.max_hours)
        runner.pool.shutdown()
    except BaseException as e:                                  # noqa: BLE001
        log("ERROR %r" % (e,))
        raise
    finally:
        if locked:
            release_lock(log)
        log("END exit_code=%d" % code)
    return code


if __name__ == "__main__":
    sys.exit(main())
