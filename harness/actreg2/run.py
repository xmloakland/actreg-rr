"""Run a block of the paper-2 queue on one GPU, resumably.

    python -m actreg2.run --block 1 --dry-run     # count jobs and GPU-hours, touch nothing
    python -m actreg2.run --block 1               # train + evaluate, skipping finished jobs
    python -m actreg2.run --block 1 --max-hours 10  # stop cleanly before starting a job
                                                  # that would exceed the budget
    python -m actreg2.run --status                # progress of every block

Jobs run seed-major (all cells of seed s before seed s+1), so a queue stopped at any point
leaves every cell within one run of the others; the analysis pairs over common seeds and
reports n per test. Every finished job is written atomically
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
import sys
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
        from .modeling import decoding_snapshot, model_revision
        if Session.loader is not None:
            self.tok, self.model, self.probe = Session.loader(model_key)
        else:
            rev = self.frozen.get("revisions", {}).get(model_key)
            self.tok, self.model = load_model(model_key, revision=rev)
            self.probe = Probe(model_key)
        self.revision = model_revision(self.model)
        fz_rev = self.frozen.get("revisions", {}).get(model_key)
        if fz_rev and self.revision and fz_rev != self.revision:
            raise SystemExit("REFUSING: %s loaded revision %s, frozen %s"
                             % (model_key, self.revision, fz_rev))
        self.decoding = decoding_snapshot(self.model)
        self.expected_decoding = self.frozen.get("decoding", {}).get(model_key)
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
        rows = [self.train_rows[i] for i in self.kept]
        if os.path.exists(path) and not SMOKE:
            cached = S.read_json(path)
            self.scores = np.asarray(cached["scores"])
            # the cache must still describe this model, probe and corpus
            n = min(K.SCORE_RECHECK_N, len(rows))
            fresh = G.base_scores(self.tok, self.model, rows[:n], self.probe)
            if len(self.scores) != len(rows) or \
                    np.max(np.abs(fresh - self.scores[:n])) > K.SCORE_RECHECK_TOL:
                raise SystemExit("REFUSING: %s is stale (base scores differ from a fresh "
                                 "recomputation: %s vs %s)" % (path, fresh, self.scores[:n]))
        else:
            self.scores = G.base_scores(self.tok, self.model, rows, self.probe)
            cached = {"scores": self.scores.tolist(), "taus": G.plan_taus(self.scores),
                      "probe": os.path.basename(self.probe.path), "smoke": SMOKE,
                      "revision": self.revision, "decoding": self.decoding}
            S.write_json(path, cached)
        # paper 1's own gate positive control (gate_sweep.py): frozen tau -> mean gate 0.18757
        if self.model_key == "qwen3b" and not SMOKE and Session.loader is None:
            g0 = float(G.gates_at(self.scores, K.PAPER1_TAU).mean())
            if abs(g0 - K.PAPER1_GBAR) > K.PAPER1_GBAR_TOL:
                raise SystemExit("REFUSING: gate positive control failed: paper 1's tau %.4f "
                                 "gives mean gate %.5f here, %.5f in paper 1. The layer, prompt "
                                 "wrapping, probe or checkpoint differs."
                                 % (K.PAPER1_TAU, g0, K.PAPER1_GBAR))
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
        f2 = dict(self.frozen.get("F2") or {})
        if not self.frozen:
            # pilot: F2 runs use the loss scale the f2grad item chose, so calibration and the
            # confirmatory runs share one numerical regime
            f2["loss_scale"] = pilot_f2_loss_scale()
        iv, diag = train_one(self.model, self.examples, self.gates_for(job.gate), self.probe,
                             family=job.family, objective=job.objective, lam=job.lam,
                             seed=job.seed, steps=steps, lr=job.lr,
                             grad_ckpt=bool(f2.get("grad_ckpt")) and job.family == "F2",
                             loss_scale=float(f2.get("loss_scale", 1.0))
                             if job.family == "F2" else 1.0)
        meta = {"job": job.__dict__, "diag": diag, "tau": self.taus.get(job.gate),
                "achieved_gate": diag["gate_mean_corpus"] if job.gate else None,
                "frozen_sha": S.sha(self.frozen) if self.frozen else None,
                "revision": self.revision, "commit": self.commit, "smoke": SMOKE}
        save(iv, S.adapter_path(job), meta)
        S.write_json(S.sidecar(job), {**meta, "pt_sha256": S.file_sha256(S.adapter_path(job))})
        S.ledger({"kind": "train", "key": job.key, "sec": diag["sec"], "vram_gb": diag["vram_gb"],
                  "loss_final": diag["loss_final"], "smoke": SMOKE})
        del iv
        return diag

    def check_distinct(self, trains: list):
        """Outcome-neutral check 4 over one (model, family, seed) group of trainings."""
        from .families import load
        from .trainer import assert_distinct
        if len(trains) < 2:
            return None
        self.use(trains[0].model)
        ivs = {t.key: load(self.model, S.adapter_path(t)) for t in trains}
        return assert_distinct(ivs, trains[0].seed)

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
            side = path[:-3] + ".json"
            if not (os.path.exists(path) and os.path.exists(side)):
                raise SystemExit("REFUSING TO EVALUATE: adapter missing: %s" % path)
            am = S.read_json(side)
            if self.frozen and am.get("frozen_sha") != S.sha(self.frozen):
                raise SystemExit("REFUSING TO EVALUATE: %s was trained under a different "
                                 "frozen design" % path)
            gate = am["job"].get("gate")
            if gate and am.get("tau") != self.taus.get(gate):
                raise SystemExit("REFUSING TO EVALUATE: %s was trained at tau %s, the design "
                                 "now says %s" % (path, am.get("tau"), self.taus.get(gate)))
            sha_now = S.file_sha256(path)
            if sha_now != am.get("pt_sha256"):
                raise SystemExit("REFUSING TO EVALUATE: %s changed after training" % path)
            extra.update(adapter_sha256=sha_now, adapter_tau=am.get("tau"),
                         adapter_achieved_gate=am.get("achieved_gate"))
            iv = load(self.model, path)
        tmpl = self.prompts[job.prompt]
        gen = SMOKE_GEN if SMOKE else None
        t0 = time.time()
        dec = {"decoding": self.expected_decoding}
        if job.surface == "dev":
            summary = eval_dev(self.tok, self.model, self.dev_rows, tmpl, iv=iv, bs=self.bs,
                               **dec, **({"max_new": gen} if gen else {}))
            recs = []
        else:
            recs = eval_bench(self.tok, self.model, self.tasks, tmpl, iv=iv, bs=self.bs,
                              prefix=prefix, label=job.key, **dec,
                              **({"max_new": gen} if gen else {}))
            summary = summarize(recs)
        out = {"meta": {"job": job.__dict__, "commit": self.commit, "smoke": SMOKE,
                        "n_tasks": len(self.tasks), "oracle_excluded":
                            sorted(k for k, v in self.floor.items() if not v),
                        "frozen_sha": S.sha(self.frozen) if self.frozen else None,
                        "revision": self.revision, "decoding": self.decoding,
                        "sec": round(time.time() - t0, 1), **extra},
               "summary": summary, "recs": recs}
        S.write_json(S.cell_path(job), out)
        S.ledger({"kind": "eval", "key": job.key, "model": job.model, **summary,
                  "sec": out["meta"]["sec"], "smoke": SMOKE})
        return summary


def pilot_f2_loss_scale() -> float:
    path = os.path.join(K.OUT, K.PRIMARY_MODEL, "f2grad.json")
    return float(S.read_json(path)["chosen_loss_scale"]) if os.path.exists(path) else 1.0


def _groups(jobs):
    g = {}
    for x in jobs:
        if isinstance(x, D.Train):
            g.setdefault((x.model, x.family, x.seed), []).append(x)
    return g


def _check_group(session, key, trains):
    diffs = session.check_distinct(trains)          # raises SystemExit if any are identical
    if diffs is not None:
        S.ledger({"kind": "distinct", "model": key[0], "family": key[1], "seed": key[2],
                  "min_diff": min(diffs.values()), "shas": S.adapter_shas(trains)})


def _exclude(job, err) -> None:
    """Pre-registered: a non-finite run excludes its whole (model, family, seed) group."""
    rec = {"model": job.model, "family": job.family, "seed": job.seed, "job": job.key,
           "error": str(err)}
    S.write_json(S.exclusion_path(job.model, job.family, job.seed), rec)
    S.ledger({"kind": "nonfinite", **rec})
    print("[run] NON-FINITE: %s. Group (%s, %s, seed %d) excluded and will be replaced by the "
          "next unused seed (pre-registered rule)." % (err, job.model, job.family, job.seed),
          flush=True)


def execute(jobs: list, session: Session, max_hours: float | None = None) -> dict:
    t0, n_done = time.time(), 0
    fz = session.frozen or None
    groups = _groups(jobs)
    # Check 4 for every finished group that was never checked (e.g. a crash between the
    # last training and the check, or a rerun after a refused check). A failing group halts
    # the run before any of its cells can be evaluated.
    for key, trains in groups.items():
        if len(trains) > 1 and all(S.done(t, fz) for t in trains) \
                and not S.distinct_recorded(*key, S.adapter_shas(trains)):
            _check_group(session, key, trains)
    todo = [j for j in jobs if not S.done(j, fz)]
    n_skip = len(jobs) - len(todo)
    dead, n_excluded = set(), 0
    for j in todo:
        grp = _group_of(j)
        if grp in dead:
            continue
        if max_hours is not None:
            spent = (time.time() - t0) / 3600
            if spent + j.minutes() / 60 > max_hours:
                print("[run] budget of %.1f h reached; stopping cleanly before %s"
                      % (max_hours, j.key), flush=True)
                break
        if isinstance(j, D.Train):
            from .trainer import NonFiniteError
            try:
                session.train(j)
            except NonFiniteError as e:
                _exclude(j, e)
                dead.add(grp)
                n_excluded += 1
                continue
            key = (j.model, j.family, j.seed)
            if all(S.done(x, fz) for x in groups[key]):
                _check_group(session, key, groups[key])
        else:
            if j.arm not in ("base", "incontext"):
                from .analysis import parse_arm
                a = parse_arm(j.arm)
                key = (a["model"], a["family"], a["seed"])
                if len(groups.get(key, [])) > 1 and \
                        not S.distinct_recorded(*key, S.adapter_shas(groups[key])):
                    raise SystemExit("REFUSING TO EVALUATE %s: adapter divergence (check 4) "
                                     "is not recorded for %s" % (j.key, key))
            session.evaluate(j)
        n_done += 1
    left = [j for j in todo if not S.done(j, fz) and _group_of(j) not in dead]
    return {"done": n_done, "skipped": n_skip, "remaining": len(left),
            "excluded_groups": n_excluded, "hours": round((time.time() - t0) / 3600, 2)}


def _group_of(j):
    if isinstance(j, D.Train):
        return (j.model, j.family, j.seed)
    if j.arm in ("base", "incontext"):
        return None
    from .analysis import parse_arm
    a = parse_arm(j.arm)
    return (a["model"], a["family"], a["seed"]) if a else None


def status(frozen: dict) -> dict:
    out = {}
    for b in ("1", "2", "3", "4"):
        try:
            jobs = D.block_jobs(b, frozen)
        except (KeyError, SystemExit) as e:
            out[b] = {"error": str(e)}
            continue
        left = [j for j in jobs if not S.done(j, frozen)]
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
    left = [j for j in jobs if not S.done(j, frozen)]
    est = D.estimate(left)
    print("[run] block %s: %d jobs, %d remaining (%d train, %d eval), about %.1f GPU-h"
          % (a.block, len(jobs), len(left), est["train"], est["eval"], est["gpu_hours"]),
          flush=True)
    if a.dry_run:
        return
    session, t0 = Session(frozen), time.time()
    while True:
        budget = None if a.max_hours is None else a.max_hours - (time.time() - t0) / 3600
        res = execute(jobs, session, budget)
        print("[run] %s" % json.dumps(res), flush=True)
        if not res["excluded_groups"]:
            break
        jobs = D.block_jobs(a.block, frozen)       # adds the replacement seeds
        res["remaining"] = len([j for j in jobs if not S.done(j, frozen)])
        if budget is not None and budget <= 0:
            break
    if res["remaining"]:
        sys.exit(3)          # budget stop: tells run_queue.ps1 not to start the next block


if __name__ == "__main__":
    main()
