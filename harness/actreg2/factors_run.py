"""Session, storage and the resumable executor of the factor studies (actreg2.factors).

Tree (default <repo>/runs_factors, override ACTREG2_OUT; never an earlier run tree):

  <OUT>/<model>/adapters/<train key>.pt            trained F1/F2/layer state
  <OUT>/<model>/adapters/<train key>__at<k>.pt     diag snapshots
  <OUT>/<model>/adapters/<train key>.json          training sidecar (diagnostics, shas)
  <OUT>/<model>/cells/<eval key>.json              {"meta", "summary", "recs"}; per task:
                                                   gen, test_pass, joint, mean_red, prompt
  <OUT>/<model>/excluded/<train key>.json          non-finite training (no replacement)
  <OUT>/ledger.jsonl                               one line per finished job, append-only
  <OUT>/logs/factors_<time>.log                    one log per invocation

A job is done when its output file exists (files are written atomically and never
overwritten: `write_new` refuses an existing path). A done job missing from the ledger
(a crash between the two writes) gets a `recovered` ledger line; it is never rerun.
Full fine-tuning keeps no weights: its training job trains, evaluates every cell of that
run in-process, and writes the sidecar last, so it is done only when all its cells are.
"""
from __future__ import annotations

import gc
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np

from . import config as K
from . import confirm as C
from . import factors_jobs as J
from . import factors_train as FT
from . import run as R
from . import store as S

DEFAULT_OUT = os.path.join(K.REPO, "runs_factors")
FORBIDDEN = ("runs", "runs_confirm", "runs_confirm2", "runs_s1b", "runs_next")


def resolve_out(path: str | None = None) -> str:
    """ACTREG2_OUT (or `path`) if set, else <repo>/runs_factors; refuses earlier trees."""
    out = os.path.abspath(path or os.environ.get("ACTREG2_OUT") or DEFAULT_OUT)
    name = os.path.basename(os.path.normpath(out)).lower()
    locus = os.path.normcase(os.path.abspath(os.path.join(K.REPO, os.pardir, "actreg_rr_locus")))
    if name in FORBIDDEN or os.path.normcase(out).startswith(locus):
        raise SystemExit("REFUSING: %s holds earlier runs; the factor studies write to their "
                         "own tree (default %s)" % (out, DEFAULT_OUT))
    K.OUT = out
    return out


# =========================================================================== storage
def adapter_path(t: J.FTrain, at: int | None = None) -> str:
    suffix = "__at%d" % at if at is not None else ""
    return os.path.join(S.mdir(t.model, "adapters"), t.key + suffix + ".pt")


def sidecar(t: J.FTrain) -> str:
    return os.path.join(S.mdir(t.model, "adapters"), t.key + ".json")


def cell_path(e: J.FEval) -> str:
    return os.path.join(S.mdir(e.model, "cells"), e.key + ".json")


def excluded_path(t: J.FTrain) -> str:
    return os.path.join(S.mdir(t.model, "excluded"), t.key + ".json")


def write_new(path: str, obj):
    """Atomic write that never replaces an existing results file."""
    if os.path.exists(path):
        raise FileExistsError("REFUSING to overwrite %s" % path)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def done(job) -> bool:
    if isinstance(job, J.FTrain):
        if not os.path.exists(sidecar(job)):
            return False
        if job.spec.kind == "full":
            return True
        return os.path.exists(adapter_path(job)) and all(
            os.path.exists(adapter_path(job, k)) for k in job.spec.ckpts)
    return os.path.exists(cell_path(job))


def is_excluded(job) -> bool:
    t = job if isinstance(job, J.FTrain) else job.train
    return t is not None and os.path.exists(excluded_path(t))


def pending(js: list) -> list:
    return [j for j in js if not done(j) and not is_excluded(j)]


# =========================================================================== log
def git_state() -> str:
    try:
        h = subprocess.run(["git", "-C", K.REPO, "rev-parse", "HEAD"], capture_output=True,
                           text=True, timeout=10).stdout.strip()
        dirty = subprocess.run(["git", "-C", K.REPO, "status", "--porcelain", "--", "harness"],
                               capture_output=True, text=True, timeout=10).stdout.strip()
        return h + (" (harness has uncommitted changes)" if dirty else "")
    except Exception:
        return "unknown"


def env_info() -> dict:
    info = {"python": platform.python_version(), "platform": platform.platform()}
    try:
        import torch
        import transformers
        info.update(torch=torch.__version__, transformers=transformers.__version__,
                    cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    except Exception as e:
        info["torch_error"] = str(e)
    try:
        import bitsandbytes
        info["bitsandbytes"] = bitsandbytes.__version__
    except Exception:
        info["bitsandbytes"] = None
    return info


class Log:
    """One log file per invocation: command, commit, environment; a line per finished
    unit; an END line with the exit code."""

    def __init__(self, out: str, argv: list):
        d = os.path.join(out, "logs")
        os.makedirs(d, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        path, i = os.path.join(d, "factors_%s.log" % stamp), 1
        while os.path.exists(path):
            path, i = os.path.join(d, "factors_%s_%d.log" % (stamp, i)), i + 1
        self.path = path
        self.line("START command: %s" % " ".join([sys.executable, "-m", "actreg2.factors"] + argv))
        self.line("commit: %s" % git_state())
        self.line("env: %s" % json.dumps(env_info()))
        self.line("output: %s" % out)

    def line(self, msg: str):
        s = "[%s] %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg)
        print(s, flush=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(s + "\n")

    def end(self, code: int, extra: str = ""):
        self.line("END exit=%d %s" % (code, extra))


class _NoLog:
    path = None

    def line(self, msg):
        print(msg, flush=True)


# =========================================================================== session
class FxSession(C.ConfirmSession):
    """ConfirmSession (model, frozen decoding and revision checks, bench gate, V/T split)
    plus the factor trainings, and models without a probe (the 1.5B pilot)."""

    extra_loader = None     # tests: model_key -> (tok, model) for J.EXTRA_MODELS
    full_loader = None      # tests: model_key -> a fresh fp32 model for full fine-tuning

    def __init__(self, frozen: dict | None, log=None):
        super().__init__(frozen)
        self.log = log or _NoLog()

    def use(self, model_key: str):
        if model_key in K.MODELS:
            return super().use(model_key)
        if model_key == self.model_key:
            return
        self.release()
        self._load_extra(model_key)

    def _load_extra(self, key: str):
        from . import bench
        from .modeling import decoding_snapshot, get_layers, model_revision
        from .trainer import build_examples
        if FxSession.extra_loader is not None:
            self.tok, self.model = FxSession.extra_loader(key)
        else:
            self.tok, self.model = load_hf(J.model_hf(key), "float16")
            n = len(get_layers(self.model))
            if n != J.EXTRA_MODELS[key]["n_layers"]:
                raise SystemExit("REFUSING: %s has %d layers, expected %d"
                                 % (key, n, J.EXTRA_MODELS[key]["n_layers"]))
        self.probe, self.taus, self.force_grad_ckpt = None, {}, False
        self.revision = model_revision(self.model)
        self.decoding, self.expected_decoding = decoding_snapshot(self.model), None
        self.model_key, self.bs = key, J.model_bs(key)
        self.read_layer = J.read_layer(key)
        self._rows_tasks()
        self.examples, self.kept = build_examples(self.tok, self.train_rows, self.model.device)
        self.tasks, self.floor = bench.prepared_tasks()
        if R.SMOKE:
            self.tasks = self.tasks[:R.SMOKE_TASKS]
        self.prompts = bench.load_prompts()

    def _rows_tasks(self):
        with open(K.TRAIN_CORPUS, encoding="utf-8") as f:
            self.train_rows = json.load(f)
        if R.SMOKE:
            self.train_rows = self.train_rows[:6]

    # -- training --------------------------------------------------------------------
    def _train_kw(self, sp: J.FSpec) -> dict:
        import torch
        f2 = dict(self.frozen.get("F2") or {})
        fp16 = next(self.model.parameters()).dtype == torch.float16
        if sp.kind == "F2":
            return {"loss_scale": float(f2.get("loss_scale", 1.0)),
                    "grad_ckpt": bool(f2.get("grad_ckpt")) or bool(self.force_grad_ckpt)}
        if sp.kind == "layer":
            return {"loss_scale": FT.FT_LOSS_SCALE if fp16 else 1.0, "grad_ckpt": False}
        return {"loss_scale": 1.0, "grad_ckpt": False}

    def train_fx(self, job: J.FTrain) -> dict:
        self.use(job.model)
        sp = job.spec
        steps = min(sp.steps, R.SMOKE_STEPS) if R.SMOKE and not sp.ckpts else sp.steps
        meta = self._train_meta(job)
        shas = {}

        def on_ckpt(step, iv, point):
            p = adapter_path(job, step)
            FT.save_adapter(iv, p, {**meta, "at": step, "point": point})
            shas[str(step)] = S.file_sha256(p)
        iv, diag = FT.train_fx(
            self.model, self.examples, make_iv=lambda: FT.build_iv(self.model, sp, self.read_layer),
            seed=job.seed, steps=steps, lr=sp.lr, bs=sp.bs, ckpts=sp.ckpts, on_ckpt=on_ckpt,
            norm_every=J.NORM_EVERY, diag_examples=self.examples if sp.kind == "F1" else None,
            label=job.key, **self._train_kw(sp))
        meta.update(diag=diag, edit_layer=iv.edit_layer, lora_layers=iv.lora_layers,
                    n_params=diag["n_params"])
        FT.save_adapter(iv, adapter_path(job), meta)
        side = {**meta, "pt_sha256": S.file_sha256(adapter_path(job)), "ckpt_sha256": shas}
        write_new(sidecar(job), side)
        self._done_train(job, diag)
        del iv
        return diag

    def _train_meta(self, job: J.FTrain) -> dict:
        sp = job.spec
        return {"factors": True, "job": {"key": job.key, "model": job.model, "seed": job.seed,
                                         "spec": J.spec_dict(sp)},
                "read_layer": self.read_layer, "read_hidden": self.read_layer + 1,
                "layer_hidden": sp.layer + 1 if sp.layer is not None else None,
                "n_examples": len(self.examples), "objective": "task", "lam": 0.0,
                "frozen_sha": S.sha(self.frozen) if self.frozen else None,
                "revision": self.revision, "commit": self.commit, "smoke": R.SMOKE,
                "gpu_smoke": bool(getattr(self, "gpu_smoke", False))}

    def _done_train(self, job, diag):
        S.ledger({"kind": "fx_train", "key": job.key, "sec": diag["sec"], "vram_gb": diag["vram_gb"],
                  "loss_final": diag["loss_final"], "n_params": diag["n_params"], "smoke": R.SMOKE})
        self.log.line("TRAIN %s sec %.1f vram %s loss %.4f->%.4f n_params %d edit_norm %.4g"
                      % (job.key, diag["sec"], diag["vram_gb"], diag["loss0"], diag["loss_final"],
                         diag["n_params"], diag["points"][max(diag["points"])]["edit_norm"]))

    # -- evaluation ------------------------------------------------------------------
    def _load_eval_iv(self, job: J.FEval):
        t = job.train
        path, side = adapter_path(t, job.at), sidecar(t)
        if not (os.path.exists(path) and os.path.exists(side)):
            raise SystemExit("REFUSING TO EVALUATE: adapter missing: %s" % path)
        am = S.read_json(side)
        want = am["ckpt_sha256"].get(str(job.at)) if job.at is not None else am["pt_sha256"]
        sha_now = S.file_sha256(path)
        if sha_now != want:
            raise SystemExit("REFUSING TO EVALUATE: %s changed after training" % path)
        d = am["diag"]
        point = d["points"].get(str(job.at if job.at is not None else max(map(int, d["points"]))))
        info = {"adapter_sha256": sha_now, "train_diag": {
            k: d.get(k) for k in ("kind", "lr", "bs", "steps", "examples_seen", "n_params",
                                  "sec", "vram_gb", "loss_final", "loss_scale", "optimizer")},
            "train_point": point, "at": job.at}
        return FT.load_adapter(self.model, path), info

    def eval_fx(self, job: J.FEval, model=None, info: dict | None = None) -> dict:
        """model/info: the full fine-tuning path passes its in-memory model."""
        from .evaluate import eval_bench, summarize
        if model is None:
            self.use(job.model)
            model = self.model
        iv, extra = None, dict(info or {})
        if job.train is not None and job.kind != "full":
            iv, ex = self._load_eval_iv(job)
            extra.update(ex)
        tasks = self.part_tasks(job.part)
        tmpl = self.prompts[job.prompt]
        t0 = time.time()
        gen = {"max_new": R.SMOKE_GEN} if R.SMOKE else {}
        recs = eval_bench(self.tok, model, tasks, tmpl, iv=iv, bs=self.bs, label=job.key,
                          decoding=self.expected_decoding, **gen)
        for r, t in zip(recs, tasks):
            r["prompt_name"], r["prompt"] = job.prompt, tmpl.format(code=t["source"])
        summary = summarize(recs)
        out = {"meta": {"factors": True, "job": {"key": job.key, "arm": job.arm, "part": job.part,
                                                 "prompt": job.prompt, "model": job.model,
                                                 "at": job.at},
                        "commit": self.commit, "smoke": R.SMOKE, "n_tasks": len(tasks),
                        "gpu_smoke": bool(getattr(self, "gpu_smoke", False)),
                        "oracle_excluded": sorted(k for k, v in self.floor.items() if not v),
                        "frozen_sha": S.sha(self.frozen) if self.frozen else None,
                        "revision": self.revision, "decoding": self.decoding,
                        "sec": round(time.time() - t0, 1), **extra},
               "summary": summary, "recs": recs}
        write_new(cell_path(job), out)
        S.ledger({"kind": "fx_eval", "key": job.key, **summary, "sec": out["meta"]["sec"],
                  "smoke": R.SMOKE})
        self.log.line("EVAL %s sec %.1f pass %.3f joint %.3f n %d"
                      % (job.key, out["meta"]["sec"], summary["pass"], summary["joint"], len(recs)))
        del iv
        return summary


# the full fine-tuning path lives in its own module (file-size rule); bound here
from . import factors_full as _FULL                     # noqa: E402

FxSession.run_full = _FULL.run_full
FxSession.free_model = _FULL.free_model


def load_hf(hf: str, dtype: str):
    """modeling.load_model for a model outside config.MODELS (same steps, same pinning)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from .modeling import device, log, pin_decoding
    log("loading", hf, dtype)
    tok = AutoTokenizer.from_pretrained(hf)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(hf, dtype=getattr(torch, dtype),
                                                 device_map=device())
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    pin_decoding(model, tok)
    return tok, model


# =========================================================================== executor
def _is_oom(e: BaseException) -> bool:
    return C._is_oom(e)


def _exclude(job: J.FTrain, err, log) -> None:
    rec = {"key": job.key, "seed": job.seed, "error": str(err)}
    write_new(excluded_path(job), rec)
    S.ledger({"kind": "fx_nonfinite", **rec})
    log.line("EXCLUDED %s: %s (no replacement seed)" % (job.key, err))


def recover_ledger(js: list, log) -> int:
    keys = {r.get("key") for r in S.ledger_records()}
    n = 0
    for j in js:
        if done(j) and j.key not in keys:
            S.ledger({"kind": "fx_recovered", "key": j.key})
            n += 1
    if n:
        log.line("RECOVERED %d finished jobs missing from the ledger" % n)
    return n


def execute(js: list, session: FxSession, costs: J.Costs, max_hours: float | None = None) -> dict:
    from .trainer import NonFiniteError
    t0, n_done, n_exc, stopped = time.time(), 0, 0, False
    recover_ledger(js, session.log)
    todo = pending(js)
    for j in todo:
        if done(j) or is_excluded(j):
            continue
        if max_hours is not None and (time.time() - t0 + costs.sec(j)) / 3600 > max_hours:
            session.log.line("BUDGET %.2f h reached; stopping cleanly before %s" % (max_hours, j.key))
            stopped = True
            break
        if isinstance(j, J.FTrain):
            try:
                if j.spec.kind == "full":
                    session.run_full(j, [e for e in js if isinstance(e, J.FEval) and e.train == j])
                else:
                    session.train_fx(j)
            except NonFiniteError as e:
                _exclude(j, e, session.log)
                n_exc += 1
                continue
        else:
            if j.train is not None and not done(j.train):
                session.log.line("SKIP %s: its training is not done" % j.key)
                continue
            session.eval_fx(j)
        n_done += 1
        gc.collect()
    left = pending(js)
    return {"done": n_done, "skipped": len(js) - len(todo), "remaining": len(left),
            "excluded": n_exc, "stopped_on_budget": stopped,
            "hours": round((time.time() - t0) / 3600, 2)}


def status(study: str, seeds) -> dict:
    js = J.jobs(study, seeds)
    left = pending(js)
    return {"jobs": len(js), "done": len(js) - len(left) - sum(is_excluded(j) for j in js),
            "excluded": sum(is_excluded(j) for j in js if isinstance(j, J.FTrain)),
            "remaining": len(left),
            "remaining_gpu_h": J.Costs(J.load_measured(K.OUT)).estimate(left)["gpu_hours"]}


def summaries(js: list) -> dict:
    """{eval key: summary} of the finished cells among js (for the CLI and the smoke)."""
    out = {}
    for j in js:
        if isinstance(j, J.FEval) and done(j):
            out[j.key] = S.read_json(cell_path(j))["summary"]
    return out


def mean_or_none(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None
