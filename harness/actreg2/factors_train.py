"""Training for the factor studies: one loop for every level, equal to trainer.train_one.

`train_fx` with bs=1, no snapshots and an intervention factory is `trainer.train_one` for
the task-only objective step for step: the same seeding order (torch, numpy, then the
intervention's init), the same per-epoch in-place shuffle, the same Adam, the same loss
and finiteness checks (tests/test_factors.py proves bit equality). It adds:

  * gradient accumulation: an optimizer step over b consecutive examples of the SAME
    shuffled stream; loss = per-example token-mean averaged over the b examples, each
    example backpropagated separately (memory stays that of batch size 1);
  * snapshots at given steps (constant-lr Adam, nothing depends on the total step count,
    so the snapshot at step k equals a k-step run);
  * diagnostics that never feed back into optimisation: the edit norm ||BA||_F every
    NORM_EVERY steps, and at each snapshot (and the end) the mean norm of the edit's output
    over the training examples.

Two new trainable objects:

  LayerFT  every weight of one decoder layer. Precision: the trainable weights are an fp32
           master copy of the layer; its forward runs under torch.autocast(float16), so every
           matmul sees the fp16 cast of the master weights, exactly the numbers the evaluated
           fp16 copy holds. Adam updates the fp32 masters, so updates far below fp16
           resolution accumulate instead of being rounded away. Gradients reach the masters
           through fp16 matmuls; a static loss scale (FT_LOSS_SCALE) keeps them out of fp16
           underflow, and any non-finite gradient refuses the run (as trainer.train_one).
           Saved and evaluated: the fp16 cast of the trained layer.
  FullFT   every weight of the model (the 1.5B pilot). The model is loaded in fp32 (the
           masters), trained under autocast(float16) with gradient checkpointing and
           bitsandbytes 8-bit Adam; the embedding output is cast to fp16 so the residual
           stream has the precision it has at evaluation. Evaluated after `params_to(model,
           float16)` (parameters only; buffers keep the dtype an fp16 load gives them).
"""
from __future__ import annotations

import contextlib
import copy
import time

import numpy as np
import torch
import torch.nn as nn

from . import nextexp as N
from .modeling import get_layers
from .trainer import NonFiniteError

FT_LOSS_SCALE = 1024.0


# =========================================================================== trainables
class _LayerWrap(nn.Module):
    """Stands in for a decoder layer: runs `inner` (optionally under fp16 autocast) and
    returns the output in the model's dtype. Unknown attributes fall through to `inner`."""

    def __init__(self, inner: nn.Module, autocast: bool, out_dtype):
        super().__init__()
        self.inner = inner
        self._autocast, self._out_dtype = autocast, out_dtype

    def forward(self, *a, **kw):
        ctx = (torch.autocast("cuda", dtype=torch.float16) if self._autocast
               else contextlib.nullcontext())
        with ctx:
            o = self.inner(*a, **kw)
        if isinstance(o, tuple):
            return (o[0].to(self._out_dtype),) + tuple(o[1:])
        return o.to(self._out_dtype)

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self._modules["inner"], name)


class LayerFT:
    """Every weight of decoder layer `layer` trainable (train=True: fp32 masters) or a
    trained fp16 copy loaded for evaluation (train=False, state given)."""

    family = "layer"
    edit_layers = lora_layers = None

    def __init__(self, model, layer: int, *, train: bool = True, state: dict | None = None):
        self.model, self.layer = model, int(layer)
        self.edit_layer = self.layer
        layers = get_layers(model)
        if not 0 <= self.layer < len(layers):
            raise ValueError("layer %d outside 0..%d" % (self.layer, len(layers) - 1))
        self.orig = layers[self.layer]
        self.dtype = next(self.orig.parameters()).dtype
        inner = copy.deepcopy(self.orig)
        if state is not None:
            inner.load_state_dict({k: v.to(self.dtype) for k, v in state.items()}, strict=True)
        autocast = False
        if train:
            inner = inner.float()
            dev = next(inner.parameters()).device
            autocast = self.dtype == torch.float16 and dev.type == "cuda"
        for p in inner.parameters():
            p.requires_grad_(False)
        self.inner, self.autocast = inner, autocast
        self.wrap = _LayerWrap(inner, autocast, self.dtype)
        self.stash: dict = {}
        self._on = False

    def parameters(self):
        return list(self.inner.parameters())

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def state(self) -> dict:
        """What is evaluated: the trained weights cast to the model's dtype."""
        return {k: v.detach().to(self.dtype).cpu() for k, v in self.inner.state_dict().items()}

    @torch.no_grad()
    def delta_norm(self) -> float:
        s = 0.0
        for p, p0 in zip(self.inner.parameters(), self.orig.parameters()):
            s += float(((p.float() - p0.float()) ** 2).sum())
        return float(np.sqrt(s))

    @contextlib.contextmanager
    def active(self):
        layers = get_layers(self.model)
        if self._on:
            raise RuntimeError("LayerFT.active() is not re-entrant")
        layers[self.layer] = self.wrap
        self._on = True
        try:
            yield self
        finally:
            layers[self.layer] = self.orig
            self._on = False


class FullFT:
    """Every weight of `model` (loaded in fp32) trainable; see the module docstring."""

    family = "full"
    layer = edit_layer = edit_layers = lora_layers = None

    def __init__(self, model):
        self.model = model
        self.cuda = next(model.parameters()).device.type == "cuda"
        self.autocast = self.cuda and next(model.parameters()).dtype == torch.float32
        self.p0 = [p.detach().to("cpu", copy=True) for p in model.parameters()]
        self.fwd_kwargs = {"use_cache": False}
        self.optimizer_name = None
        self.stash: dict = {}

    def parameters(self):
        return list(self.model.parameters())       # tied weights appear once

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def make_optimizer(self, params, lr: float):
        if self.cuda:
            import bitsandbytes as bnb
            self.optimizer_name = "bitsandbytes.optim.Adam8bit %s" % bnb.__version__
            return bnb.optim.Adam8bit(params, lr=lr)
        self.optimizer_name = "torch.optim.Adam (CPU tests only)"
        return torch.optim.Adam(params, lr=lr)

    def forward_ctx(self):
        if self.autocast:
            return torch.autocast("cuda", dtype=torch.float16)
        return contextlib.nullcontext()

    @torch.no_grad()
    def delta_norm(self) -> float:
        s = 0.0
        for p, p0 in zip(self.model.parameters(), self.p0):
            s += float(((p.float() - p0.to(p.device).float()) ** 2).sum())
        return float(np.sqrt(s))

    @contextlib.contextmanager
    def active(self):
        h = None
        if self.autocast:
            emb = self.model.get_input_embeddings()
            h = emb.register_forward_hook(lambda m, i, o: o.to(torch.float16))
        try:
            yield self
        finally:
            if h is not None:
                h.remove()


@torch.no_grad()
def params_to(model, dtype):
    """Cast the PARAMETERS only. `model.half()` would also cast buffers such as the rotary
    inv_freq, which a model loaded in fp16 keeps in fp32; that changes generations (the
    1.5B gate caught it: 30 of 36 identical). Parameters only = exactly the fp16 load."""
    for p in model.parameters():
        p.data = p.data.to(dtype)
    return model


def build_iv(model, spec, read_layer: int, seed: int | None = None):
    """The trainable object of a factors spec (F1/F2 through nextexp.make_intervention)."""
    if spec.kind in ("F1", "F2"):
        return N.make_intervention(model, spec.nx_spec(), read_layer, seed)
    if spec.kind == "layer":
        return LayerFT(model, spec.layer)
    return FullFT(model)


# =========================================================================== diagnostics
def _ba_sq(A: torch.Tensor, B: torch.Tensor) -> float:
    """||B A||_F^2 = tr((B^T B)(A A^T)) for A (r x in), B (out x r): r x r products only."""
    A, B = A.detach().float(), B.detach().float()
    return float(torch.trace((B.t() @ B) @ (A @ A.t())))


@torch.no_grad()
def edit_norm(iv) -> float:
    """Frobenius norm of the trained change: ||BA|| (F1), sqrt(sum ||scale BA||^2) (F2),
    ||W - W0|| over every trained weight (layer, full)."""
    if hasattr(iv, "delta_norm"):
        return iv.delta_norm()
    if iv.kind == "residual":
        if getattr(iv, "edit_layers", None):
            return float(np.sqrt(sum(_ba_sq(e.A.weight, e.B.weight) for e in iv.edits.values())))
        return float(np.sqrt(_ba_sq(iv.module.A.weight, iv.module.B.weight)))
    return float(np.sqrt(sum(m.scale ** 2 * _ba_sq(m.A, m.B) for m in iv.lora.values())))


@torch.no_grad()
def edit_output_norm(model, iv, examples) -> dict:
    """Mean L2 norm of the single residual edit's output B A h over the training examples
    (target-span tokens and all tokens), and of h itself on target tokens. Must be called
    with the intervention active. Forward passes only; no RNG is consumed."""
    acc = np.zeros(5)                 # sum_tgt, n_tgt, sum_all, n_all, sum_h_tgt
    cur: dict = {}

    def hook(m, inp, out):
        h = inp[0].float()
        d = m.B(m.A(h))[0].norm(dim=-1)
        hn = h[0].norm(dim=-1)
        mask = cur["mask"][: d.shape[0]]
        acc[:] += [float(d[mask].sum()), float(mask.sum()), float(d.sum()), d.shape[0],
                   float(hn[mask].sum())]
    handle = iv.module.register_forward_hook(hook)
    t0 = time.time()
    try:
        for ids, labels in examples:
            cur["mask"] = labels[0] != -100
            model(input_ids=ids)
    finally:
        handle.remove()
    return {"edit_out_norm_tgt": acc[0] / max(acc[1], 1), "edit_out_norm_all": acc[2] / max(acc[3], 1),
            "h_norm_tgt": acc[4] / max(acc[1], 1), "n_tgt_tokens": int(acc[1]),
            "diag_sec": round(time.time() - t0, 2)}


def point_diag(model, iv, examples) -> dict:
    d = {"edit_norm": edit_norm(iv)}
    single = getattr(iv, "kind", None) == "residual" and not getattr(iv, "edit_layers", None)
    if examples is not None and single:
        d.update(edit_output_norm(model, iv, examples))
    return d


# =========================================================================== loop
def example_stream(n: int):
    """trainer.train_one's order: one list shuffled in place at the start of every epoch."""
    order = list(range(n))
    while True:
        np.random.shuffle(order)
        for i in order:
            yield i


def accumulate(model, examples, batch, params, *, loss_scale: float = 1.0, ctx=None,
               fwd_kwargs=None, where: str = "") -> float:
    """Backpropagate mean_i(token-mean loss of example i) over `batch`, one example at a
    time. With one example this is train_one's step exactly. Returns the mean loss."""
    b, vals = len(batch), []
    for idx in batch:
        ids, labels = examples[idx]
        with (ctx() if ctx is not None else contextlib.nullcontext()):
            out = model(input_ids=ids, labels=labels, **(fwd_kwargs or {}))
        l_task = out.loss.float()
        if not torch.isfinite(l_task):
            raise NonFiniteError("%s: non-finite loss" % where)
        loss = l_task if b == 1 else l_task / b
        if loss_scale != 1.0:
            (loss * loss_scale).backward()
        else:
            loss.backward()
        vals.append(float(l_task.item()))
    if loss_scale != 1.0:
        for p in params:
            if p.grad is not None:
                p.grad.div_(loss_scale)
    for p in params:
        if p.grad is not None and not torch.isfinite(p.grad).all():
            raise NonFiniteError("%s: non-finite gradient" % where)
    return vals[0] if b == 1 else float(np.mean(vals))


def _setup(model, iv, lr, grad_ckpt):
    params = iv.parameters()
    for p in params:
        p.requires_grad_(True)
    opt = (iv.make_optimizer(params, lr) if hasattr(iv, "make_optimizer")
           else torch.optim.Adam(params, lr=lr))
    if grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.train()
    if next(model.parameters()).device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    return params, opt


def train_fx(model, examples, *, make_iv, seed: int, steps: int, lr: float, bs: int = 1,
             ckpts=(), on_ckpt=None, norm_every: int = 0, diag_examples=None,
             loss_scale: float = 1.0, grad_ckpt: bool = False, label: str = ""):
    """Returns (iv, diag). on_ckpt(step, iv, point) is called with the intervention active
    at every snapshot step; diag_examples (or None) feed the edit-output norm."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    iv = make_iv()                                   # init consumes the torch RNG
    params, opt = _setup(model, iv, lr, grad_ckpt)
    ctx = getattr(iv, "forward_ctx", None)
    fwd = getattr(iv, "fwd_kwargs", None)
    stream = example_stream(len(examples))
    losses, traj, points, seen = [], [], {}, []
    t0 = time.time()
    try:
        with iv.active():
            if norm_every:
                traj.append((0, edit_norm(iv)))
            for step in range(1, steps + 1):
                batch = [next(stream) for _ in range(bs)]
                seen += batch
                opt.zero_grad()
                losses.append(accumulate(model, examples, batch, params, loss_scale=loss_scale,
                                         ctx=ctx, fwd_kwargs=fwd,
                                         where="%s seed %d step %d" % (label, seed, step - 1)))
                opt.step()
                if norm_every and step % norm_every == 0:
                    traj.append((step, edit_norm(iv)))
                if step in ckpts or step == steps:
                    points[step] = point_diag(model, iv, diag_examples)
                    if on_ckpt is not None and step in ckpts:
                        on_ckpt(step, iv, points[step])
    finally:
        if grad_ckpt:
            model.gradient_checkpointing_disable()
            model.eval()
        for p in params:
            p.requires_grad_(False)
    for p in params:
        if not torch.isfinite(p).all():
            raise NonFiniteError("%s seed %d: non-finite parameters after training" % (label, seed))
    cuda = next(model.parameters()).device.type == "cuda"
    diag = {"kind": getattr(iv, "family", None), "lr": lr, "seed": seed, "bs": bs,
            "steps": steps, "examples_seen": len(seen), "n_params": iv.n_params(),
            "sec": round(time.time() - t0, 1),
            "vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if cuda else None,
            "loss0": losses[0], "loss_final": losses[-1], "loss_min": min(losses),
            "loss_trace": [round(x, 8) for x in losses], "edit_norm_every": norm_every,
            "edit_norm_trace": [[s, round(v, 8)] for s, v in traj], "points": points,
            "loss_scale": loss_scale, "grad_ckpt": grad_ckpt, "order_head": seen[:16],
            "optimizer": getattr(iv, "optimizer_name", None) or "torch.optim.Adam",
            "precision": getattr(iv, "autocast", False) and "fp32 master + fp16 autocast"
                         or "as trainer.train_one"}
    return iv, diag


# =========================================================================== storage
def save_adapter(iv, path: str, meta: dict):
    """F1/F2 through nextexp.save_iv; a LayerFT as its fp16 layer state. Atomic."""
    import os
    if isinstance(iv, LayerFT):
        tmp = path + ".tmp"
        torch.save({"factors": True, "family": "layer", "layer": iv.layer,
                    "state": iv.state(), "meta": meta}, tmp)
        os.replace(tmp, path)
    elif isinstance(iv, FullFT):
        raise ValueError("full fine-tuning keeps no adapter file")
    else:
        N.save_iv(iv, path, meta)


def load_adapter(model, path: str):
    d = torch.load(path, map_location="cpu", weights_only=False)
    if d.get("family") == "layer":
        iv = LayerFT(model, d["layer"], train=False, state=d["state"])
        iv.meta = d.get("meta", {})
        return iv
    return N.load_iv(model, path)
