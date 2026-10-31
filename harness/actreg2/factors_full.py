"""Full fine-tuning of every weight (the gated 1.5B pilot) and its GPU smoke.

Scheme (fits 24 GB for 1.5B; see factors_train.FullFT): the model is loaded in fp32 (the
master weights), trained under torch.autocast(float16) with gradient checkpointing and
bitsandbytes 8-bit Adam, static loss scale factors_train.FT_LOSS_SCALE, non-finite guard.
After training the parameters are cast to fp16 in place (buffers untouched) and evaluated on every cell of the run
in-process; no weights are kept (a 1.5B fp16 copy is 3 GB per run). The sidecar is written
last, so an interrupted run is retrained and its already-written cells are kept, not
rewritten.

The arm is GATED: `run_full` refuses unless the newest <OUT>/fullft_gate/gate_*.json (written
by `--smoke fullft`) says the training fits on the card AND the arm's evaluation path
reproduces the base model (fp32 load -> fp16 cast generates what the fp16 load generates,
and the training forward gives the fp16 model's loss at step 0).
"""
from __future__ import annotations

import gc
import os
import time

import numpy as np

from . import config as K
from . import factors_jobs as J
from . import factors_train as FT
from . import run as R
from . import store as S

GATE_DIR = "fullft_gate"
REPRO_MIN_SAME = 34                  # of 36 test tasks, identical generations
REPRO_LOSS_TOL = 2e-3                # max |loss(train forward) - loss(fp16 model)|, step 0
N_LOSS_CHECK = 8


def free_model(self):
    """Drop the session's model (keep tokenizer, tasks, prompts); the next use() reloads."""
    import torch
    if hasattr(self, "model"):
        del self.model
    self.model_key = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _fresh_fp32(self, key: str):
    from .factors_run import FxSession, load_hf
    if FxSession.full_loader is not None:
        return FxSession.full_loader(key)
    return load_hf(J.model_hf(key), "float32")[1]


def latest_gate(main_out: str) -> dict | None:
    d = os.path.join(main_out, GATE_DIR)
    if not os.path.isdir(d):
        return None
    fs = sorted(f for f in os.listdir(d) if f.startswith("gate_") and f.endswith(".json"))
    return S.read_json(os.path.join(d, fs[-1])) if fs else None


def require_gate(main_out: str):
    g = latest_gate(main_out)
    if g is None:
        raise SystemExit("REFUSING: the full fine-tuning arm is gated and no gate record exists "
                         "in %s. Run `python -m actreg2.factors --smoke fullft` first."
                         % os.path.join(main_out, GATE_DIR))
    if not (g.get("fits") and g.get("base_reproduces")):
        raise SystemExit("REFUSING: full fine-tuning of %s does not pass its gate (fits %s, base "
                         "reproduces %s; %s). The arm is not run."
                         % (g.get("model"), g.get("fits"), g.get("base_reproduces"),
                            g.get("error") or "see the gate record"))
    return g


def run_full(self, job: J.FTrain, evals: list, gated: bool = True) -> dict:
    """Train every weight, evaluate `evals` in-process, then write the sidecar."""
    import torch
    from .factors_run import cell_path, done, sidecar, write_new
    from .trainer import build_examples
    if gated:
        require_gate(getattr(self, "main_out", None) or K.OUT)
    self.use(job.model)                              # tokenizer, rows, tasks, prompts
    self.free_model()
    model = _fresh_fp32(self, job.model)
    sp = job.spec
    try:
        self.examples, self.kept = build_examples(self.tok, self.train_rows, model.device)
        meta = self._train_meta(job)
        cuda = next(model.parameters()).device.type == "cuda"
        steps = min(sp.steps, R.SMOKE_STEPS) if R.SMOKE else sp.steps
        iv, diag = FT.train_fx(model, self.examples, make_iv=lambda: FT.FullFT(model),
                               seed=job.seed, steps=steps, lr=sp.lr, bs=sp.bs,
                               loss_scale=FT.FT_LOSS_SCALE if cuda else 1.0, grad_ckpt=True,
                               label=job.key)
        del iv
        if cuda:
            FT.params_to(model, torch.float16)
        model.eval()
        info = {"weights_kept": False, "train_point": diag["points"][max(diag["points"])],
                "train_diag": {k: diag.get(k) for k in ("kind", "lr", "bs", "steps", "n_params",
                                                        "sec", "vram_gb", "loss_final",
                                                        "loss_scale", "optimizer")}}
        for e in evals:
            if done(e):
                self.log.line("KEEP %s (written by an interrupted earlier attempt)" % e.key)
                continue
            self.eval_fx(e, model=model, info=info)
        meta.update(diag=diag, n_params=diag["n_params"], weights_kept=False,
                    cells=[cell_path(e) for e in evals])
        write_new(sidecar(job), meta)
        self._done_train(job, diag)
        return diag
    finally:
        del model
        self.free_model()


# =========================================================================== smoke
def _losses(model, examples, ctx=None) -> list:
    import contextlib
    import torch
    out = []
    with torch.no_grad():
        for ids, labels in examples[:N_LOSS_CHECK]:
            with (ctx() if ctx else contextlib.nullcontext()):
                out.append(float(model(input_ids=ids, labels=labels).loss.float()))
    return out


def _gens(self, model, tasks) -> list:
    from .evaluate import eval_bench
    recs = eval_bench(self.tok, model, tasks, self.prompts["neutral"], bs=self.bs,
                      label="repro", decoding=self.expected_decoding,
                      **({"max_new": R.SMOKE_GEN} if R.SMOKE else {}))
    return [r["gen"] for r in recs]


def _repro_checks(self, key: str, rec: dict):
    """fp32 load -> fp16 cast must generate what the fp16 load generated (the stored base
    T neutral cell); the training forward (FullFT active, autocast) must give the fp16
    model's loss at step 0."""
    import torch
    from .factors_run import cell_path
    self.use(key)
    tasks = self.part_tasks("T")
    base = S.read_json(cell_path(J.FEval(key, None, "neutral", "T")))
    gens16 = [r["gen"] for r in base["recs"]]
    loss16 = _losses(self.model, self.examples)
    self.free_model()
    m = _fresh_fp32(self, key)
    try:
        iv = FT.FullFT(m)
        with iv.active():
            loss32 = _losses(m, self.examples, iv.forward_ctx)
        del iv
        if next(m.parameters()).device.type == "cuda":
            FT.params_to(m, torch.float16)
        same = sum(a == b for a, b in zip(gens16, _gens(self, m, tasks)))
    finally:
        del m
        self.free_model()
    diff = float(np.max(np.abs(np.asarray(loss16) - np.asarray(loss32))))
    need = min(REPRO_MIN_SAME, len(tasks))
    rec.update(repro_same_gens=int(same), repro_n=len(tasks), repro_need=need,
               repro_loss_maxdiff=diff, repro_loss_fp16=loss16, repro_loss_train_fwd=loss32,
               base_reproduces=bool(same >= need and diff <= REPRO_LOSS_TOL))


def smoke_full(self, main_out: str, lr: float = 1e-5, seed: int = 700) -> dict:
    """Base evaluation, reproduction checks, one full fine-tuning run (peak VRAM) and its
    evaluation on T; writes <main_out>/fullft_gate/gate_<time>.json. Returns the record."""
    import torch
    from .factors_run import _is_oom, execute
    key = J.FULL_MODEL
    rec = {"model": key, "hf": J.model_hf(key), "lr": lr, "seed": seed, "fits": False,
           "base_reproduces": False, "error": None,
           "card_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
           if torch.cuda.is_available() else None}
    t = J.FTrain(key, J.FSpec("full", lr), seed)
    base = [J.FEval(key, None, pr, "T") for pr in J.PROMPTS]
    evals = [J.FEval(key, t, pr, "T") for pr in J.PROMPTS]
    try:
        execute(base, self, J.Costs())
        _repro_checks(self, key, rec)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        diag = self.run_full(t, evals, gated=False)
        rec.update(fits=bool(diag["vram_gb"] is None or diag["vram_gb"] < 0.95 * (rec["card_gb"] or 1e9)),
                   peak_vram_gb=diag["vram_gb"], train_sec=diag["sec"], n_params=diag["n_params"],
                   optimizer=diag["optimizer"], loss0=diag["loss0"], loss_final=diag["loss_final"],
                   total_sec=round(time.time() - t0, 1))
    except RuntimeError as e:
        if not _is_oom(e):
            raise
        rec.update(fits=False, error="out of memory: %s" % str(e).splitlines()[0][:300],
                   peak_vram_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2)
                   if torch.cuda.is_available() else None)
        self.free_model()
    d = os.path.join(main_out, GATE_DIR)
    os.makedirs(d, exist_ok=True)
    from .factors_run import write_new
    stamp = "%s-%03d" % (time.strftime("%Y%m%d-%H%M%S"), int(time.time() * 1000) % 1000)
    write_new(os.path.join(d, "gate_%s.json" % stamp), rec)
    self.log.line("FULLFT GATE fits %s base_reproduces %s peak %s GB (%s)"
                  % (rec["fits"], rec["base_reproduces"], rec.get("peak_vram_gb"), rec["error"]))
    return rec
