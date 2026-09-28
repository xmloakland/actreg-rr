"""Run a block of the paper-2 queue on one GPU, resumably.

    python -m actreg2.run --block 1 --dry-run     # count jobs and GPU-hours, touch nothing
    python -m actreg2.run --block 1               # train + evaluate, skipping finished jobs
    python -m actreg2.run --block 1 --max-hours 10  # stop cleanly before starting a job
                                                  # that would exceed the budget
    python -m actreg2.run --status                # progress of every block

Jobs run seed-major (all cells of seed s before seed s+1), so a queue stopped at any point
leaves every cell with the same number of runs. Every finished job is written atomically
and logged to runs/ledger.jsonl; a crash loses only the job in flight.

Smoke mode (ACTREG2_SMOKE=1, CI and CPU tests only) caps tasks and generation length and
stamps every artifact with smoke=True; the confirmatory analysis refuses smoke artifacts.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import time

import numpy as np

from . import config as K
from . import design as D
from . import store as S

SMOKE = os.environ.get("ACTREG2_SMOKE") == "1"
SMOKE_TASKS, SMOKE_GEN, SMOKE_STEPS, SMOKE_DEV = 3, 24, 4, 3


def git_commit() -> str:
    try:
        return subprocess.run(["git", "-C", K.REPO, "rev-parse", "HEAD"], capture_output=True,
                              text=True, timeout=10).stdout.strip()
    except Exception:
        return "unknown"


class Session:
    """Holds one loaded model and everything derived from it. Switches model on demand."""

    loader = None      # tests inject (tok, model, probe) factories here

    def __init__(self, frozen: dict | None):
        self.frozen = frozen or {}
        self.model_key = None
        self.commit = git_commit()

    # -- model lifecycle ----------------------------------------------------------------
    def use(self, model_key: str):
        if model_key == self.model_key:
            return
        import torch
        from . import bench
        from .modeling import Probe, load_model
        from .trainer import build_examples
        self.release()
        if Session.loader is not None:
            self.tok, self.model, self.probe = Session.loader(model_key)
        else:
            self.tok, self.model = load_model(model_key)
            self.probe = Probe(model_key)
        self.probe.to(self.model.device)
        self.model_key = model_key
        self.bs = K.MODELS[model_key]["bs"] if model_key in K.MODELS else 4
        with open(K.TRAIN_CORPUS, encoding="utf-8") as f:
            self.train_rows = json.load(f)
        with open(K.DEV_CORPUS, encoding="utf-8") as f:
            self.dev_rows = json.load(f)
        if SMOKE:
            self.train_rows, self.dev_rows = self.train_rows[:6], self.dev_rows[:SMOKE_DEV]
        self.examples, self.kept = build_examples(self.tok, self.train_rows, self.model.device)
        self.tasks, self.floor = bench.prepared_tasks()
        if SMOKE:
            self.tasks = self.tasks[:SMOKE_TASKS]
        self.prompts = bench.load_prompts()
        self.taus = self._taus()
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

    def release(self):
        if self.model_key is None:
            return
        import torch
        for a in ("model", "tok", "probe", "examples"):
            if hasattr(self, a):
                delattr(self, a)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.model_key = None

    def _taus(self) -> dict:
        """Base-model gate scores and the bisected taus, cached per model. When a frozen
        design exists, its taus are used and the achieved rate is re-checked here."""
        from . import gate as G
        path = os.path.join(S.mdir(self.model_key, ""), "taus.json")
        if os.path.exists(path) and not SMOKE:
            cached = S.read_json(path)
            self.scores = np.asarray(cached["scores"])
        else:
            self.scores = G.base_scores(self.tok, self.model,
                                        [self.train_rows[i] for i in self.kept], self.probe)
            cached = {"scores": self.scores.tolist(), "taus": G.plan_taus(self.scores),
                      "probe": os.path.basename(self.probe.path), "smoke": SMOKE}
            S.write_json(path, cached)
        taus = {k: v["tau"] for k, v in cached["taus"].items()}
        fz = self.frozen.get("taus", {}).get(self.model_key)
        if fz:
            taus = {k: float(v) for k, v in fz.items()}
        for lab, tgt in K.GATE_TARGETS.items():
            G.assert_gate_healthy(G.gates_at(self.scores, taus[lab]), tau=taus[lab], target=tgt,
                                  context="%s/%s" % (self.model_key, lab))
        return taus

    # -- jobs ---------------------------------------------------------------------------
    def gates_for(self, gate_label):
        from . import gate as G
        if gate_label is None:
            return np.ones(len(self.examples))
        g = G.gates_at(self.scores, self.taus[gate_label])
        G.assert_gate_healthy(g, tau=self.taus[gate_label], target=K.GATE_TARGETS[gate_label],
                              context=gate_label)
        return g

    def train(self, job: D.Train) -> dict:
        from .families import save
        from .trainer import train_one
        self.use(job.model)
        steps = SMOKE_STEPS if SMOKE else K.TRAIN_STEPS
        iv, diag = train_one(self.model, self.examples, self.gates_for(job.gate), self.probe,
                             family=job.family, objective=job.objective, lam=job.lam,
                             seed=job.seed, steps=steps, lr=job.lr,
                             grad_ckpt=bool(self.frozen.get("F2", {}).get("grad_ckpt"))
                             and job.family == "F2")
        meta = {"job": job.__dict__, "diag": diag, "tau": self.taus.get(job.gate),
                "commit": self.commit, "smoke": SMOKE}
        save(iv, S.adapter_path(job), meta)
        S.ledger({"kind": "train", "key": job.key, "sec": diag["sec"], "vram_gb": diag["vram_gb"],
                  "loss_final": diag["loss_final"], "smoke": SMOKE})
        del iv
        return diag

    def check_distinct(self, model: str, family: str, seed: int):
        """Outcome-neutral check 4, once all adapters of (family, seed) exist."""
        from .families import load
        from .trainer import assert_distinct
        pats = [p for p in os.listdir(S.mdir(model, "adapters"))
                if p.startswith("%s__%s__" % (model, family)) and p.endswith("__s%d.pt" % seed)]
        if len(pats) < 2:
            return None
        ivs = {p: load(self.model, os.path.join(S.mdir(model, "adapters"), p)) for p in pats}
        return assert_distinct(ivs, seed)

    def evaluate(self, job: D.Eval) -> dict:
        from .evaluate import eval_bench, eval_dev, incontext_prefix, summarize
        from .families import load
        self.use(job.model)
        iv, prefix, extra = None, "", {}
        if job.arm == "incontext":
            prefix, idx = incontext_prefix(self.train_rows)
            extra["incontext_rows"] = idx
        elif job.arm != "base":
            path = os.path.join(S.mdir(job.model, "adapters"), job.arm + ".pt")
            if not os.path.exists(path):
                raise SystemExit("REFUSING TO EVALUATE: adapter missing: %s" % path)
            iv = load(self.model, path)
        tmpl = self.prompts[job.prompt]
        gen = SMOKE_GEN if SMOKE else None
        t0 = time.time()
        if job.surface == "dev":
            summary = eval_dev(self.tok, self.model, self.dev_rows, tmpl, iv=iv, bs=self.bs,
                               **({"max_new": gen} if gen else {}))
            recs = []
        else:
            recs = eval_bench(self.tok, self.model, self.tasks, tmpl, iv=iv, bs=self.bs,
                              prefix=prefix, label=job.key,
                              **({"max_new": gen} if gen else {}))
            summary = summarize(recs)
        out = {"meta": {"job": job.__dict__, "commit": self.commit, "smoke": SMOKE,
                        "n_tasks": len(self.tasks), "oracle_excluded":
                            sorted(k for k, v in self.floor.items() if not v),
                        "frozen_sha": S.sha(self.frozen) if self.frozen else None,
                        "sec": round(time.time() - t0, 1), **extra},
               "summary": summary, "recs": recs}
        S.write_json(S.cell_path(job), out)
        S.ledger({"kind": "eval", "key": job.key, "model": job.model, **summary,
                  "sec": out["meta"]["sec"], "smoke": SMOKE})
        return summary


def execute(jobs: list, session: Session, max_hours: float | None = None) -> dict:
    t0, n_done, n_skip = time.time(), 0, 0
    todo = [j for j in jobs if not S.done(j)]
    n_skip = len(jobs) - len(todo)
    for j in todo:
        if max_hours is not None:
            spent = (time.time() - t0) / 3600
            if spent + j.minutes() / 60 > max_hours:
                print("[run] budget of %.1f h reached; stopping cleanly before %s"
                      % (max_hours, j.key), flush=True)
                break
        if isinstance(j, D.Train):
            session.train(j)
            fam_seed = [x for x in jobs if isinstance(x, D.Train) and x.model == j.model
                        and x.family == j.family and x.seed == j.seed]
            if all(S.done(x) for x in fam_seed):
                diffs = session.check_distinct(j.model, j.family, j.seed)
                if diffs is not None:
                    S.ledger({"kind": "distinct", "model": j.model, "family": j.family,
                              "seed": j.seed, "min_diff": min(diffs.values())})
        else:
            session.evaluate(j)
        n_done += 1
    return {"done": n_done, "skipped": n_skip, "remaining": len(todo) - n_done,
            "hours": round((time.time() - t0) / 3600, 2)}


def status(frozen: dict) -> dict:
    out = {}
    for b in ("1", "2", "3", "4"):
        try:
            jobs = D.block_jobs(b, frozen)
        except (KeyError, SystemExit) as e:
            out[b] = {"error": str(e)}
            continue
        left = [j for j in jobs if not S.done(j)]
        out[b] = {"jobs": len(jobs), "done": len(jobs) - len(left),
                  "remaining_gpu_h": D.estimate(left)["gpu_hours"]}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--block", choices=["1", "2", "3", "4"])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--max-hours", type=float)
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args(argv)
    frozen = D.load_frozen(required=not (a.status or a.dry_run))
    if a.status:
        print(json.dumps(status(frozen), indent=1))
        return
    if not a.block:
        ap.error("--block is required")
    if not frozen:
        frozen = D.load_frozen(required=True)
    jobs = D.block_jobs(a.block, frozen)
    left = [j for j in jobs if not S.done(j)]
    est = D.estimate(left)
    print("[run] block %s: %d jobs, %d remaining (%d train, %d eval), about %.1f GPU-h"
          % (a.block, len(jobs), len(left), est["train"], est["eval"], est["gpu_hours"]),
          flush=True)
    if a.dry_run:
        return
    res = execute(jobs, Session(frozen), a.max_hours)
    print("[run] %s" % json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
