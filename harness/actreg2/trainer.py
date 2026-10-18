"""One training run: L = L_task + lambda * g(x) * L_align, for any family and objective.

Objectives (plan §3.3):
  task   lambda = 0 (gate-independent)
  probe  L_align = softplus(-(w.z + b)) on the target span at l*   (paper 1's ActReg)
  sham   L_align = softplus(-(v.z))      with v a fresh unit direction orthogonal to w,
         drawn per seed exactly as paper 1's `orthonormal_to` (Generator seed 1000 + seed)

The loop reproduces paper 1's `p3_exp/train.py::train_one` step for step for the residual
family: same seeding order (torch then numpy, then module init), same per-epoch shuffle,
same Adam, batch size 1, same target-span masking. Diagnostics are recorded but never feed
back into optimisation.
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F

from . import config as K
from .families import Intervention


def build_examples(tok, rows, dev) -> tuple[list, list]:
    """(input_ids, labels) with the target span budgeted to half the context (paper 1).

    Returns (examples, kept) where kept[i] is the row index of examples[i]. Index the gate
    vector with `kept` so gates stay aligned if a row is ever dropped (paper 1's corpus
    drops none, so on it examples[i] == rows[i])."""
    ex, kept = [], []
    tgt_budget = K.MAX_TOK // 2
    for ri, r in enumerate(rows):
        tgt = tok(str(r["after_code"]), truncation=True, max_length=tgt_budget)["input_ids"]
        prompt = K.PROMPT_TRAIN.format(code=str(r["before_code"]))
        pids = tok(prompt, truncation=True, max_length=K.MAX_TOK - len(tgt))["input_ids"]
        ids = torch.tensor([pids + tgt], device=dev)
        labels = ids.clone()
        labels[:, :len(pids)] = -100
        if (labels != -100).sum() == 0:
            continue
        ex.append((ids, labels))
        kept.append(ri)
    return ex, kept


def orthonormal_to(w: torch.Tensor, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(1000 + seed)
    v = torch.randn(w.shape, generator=g).to(w.device).float()
    v = v - (v @ w) / (w @ w) * w
    return v / v.norm()


class NonFiniteError(RuntimeError):
    """A non-finite loss, gradient or parameter. The run is refused, never saved: a NaN
    adapter would evaluate to pass 0 and be counted as a 'collapse'."""


def train_one(model, examples, gates, probe, *, family: str, objective: str, lam: float,
              seed: int, steps: int = K.TRAIN_STEPS, lr: float = K.F1_LR,
              grad_ckpt: bool = False, loss_scale: float = 1.0,
              make_iv=None) -> tuple[Intervention, dict]:
    """loss_scale: static loss scaling for fp16 activations (F2 only, chosen in the pilot's
    f2grad item). With 1.0 no scaling op is applied, so F1 stays bit-identical to paper 1.

    make_iv: optional zero-argument factory for the intervention (exploratory locus and
    layer-subset variants, `actreg2.nextexp`). It is called at exactly the point where the
    default `Intervention(model, family, probe.layer)` would be built, so the RNG stream is
    unchanged. None (every confirmatory path) keeps the default."""
    if objective not in K.OBJECTIVES:
        raise ValueError(objective)
    if objective == "task" and lam != 0.0:
        raise ValueError("task-only must have lambda = 0")
    if objective != "task" and lam <= 0.0:
        raise ValueError("probe/sham need lambda > 0")
    dev = model.device
    torch.manual_seed(seed)
    np.random.seed(seed)
    # init consumes the torch RNG
    iv = make_iv() if make_iv is not None else Intervention(model, family, probe.layer)
    sham_dir = orthonormal_to(probe.w, seed) if objective == "sham" else None
    params = iv.parameters()
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=lr)
    if grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.train()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    order = list(range(len(examples)))
    losses, aligns, terms, gates_used = [], [], [], []
    t0, step = time.time(), 0
    try:
        with iv.active():
            while step < steps:
                np.random.shuffle(order)
                for idx in order:
                    if step >= steps:
                        break
                    ids, labels = examples[idx]
                    opt.zero_grad()
                    out = model(input_ids=ids, labels=labels)
                    l_task = out.loss.float()
                    loss, a_v, t_v = l_task, None, 0.0
                    if lam > 0:
                        ht = iv.stash["h"][0][labels[0] != -100]
                        if ht.shape[0] > 0:
                            z = probe.z(ht)
                            score = z @ sham_dir if objective == "sham" else z @ probe.w + probe.b
                            l_align = F.softplus(-score).mean()
                            loss = l_task + lam * float(gates[idx]) * l_align
                            a_v = float(l_align.item())
                            t_v = float(lam * gates[idx] * a_v)
                    if not torch.isfinite(loss):
                        raise NonFiniteError("%s/%s seed %d: non-finite loss at step %d"
                                             % (family, objective, seed, step))
                    if loss_scale != 1.0:
                        (loss * loss_scale).backward()
                        for p in params:
                            if p.grad is not None:
                                p.grad.div_(loss_scale)
                    else:
                        loss.backward()
                    for p in params:
                        if p.grad is not None and not torch.isfinite(p.grad).all():
                            raise NonFiniteError("%s/%s seed %d: non-finite gradient at step %d"
                                                 % (family, objective, seed, step))
                    opt.step()
                    losses.append(float(l_task.item()))
                    aligns.append(a_v)
                    terms.append(t_v)
                    gates_used.append(float(gates[idx]))
                    step += 1
    finally:
        if grad_ckpt:
            model.gradient_checkpointing_disable()
            model.eval()
        for p in params:
            p.requires_grad_(False)

    for p in params:
        if not torch.isfinite(p).all():
            raise NonFiniteError("%s/%s seed %d: non-finite parameters after training"
                                 % (family, objective, seed))
    if lam > 0 and not any(t > 0 for t in terms):
        raise RuntimeError("%s/%s seed %d: the alignment term never contributed (lambda=%g); "
                           "refusing an inert regularizer" % (family, objective, seed, lam))

    def head_tail(xs, head):
        k = max(1, len(xs) // 10)
        v = [x for x in (xs[:k] if head else xs[-k:]) if x is not None]
        return float(np.mean(v)) if v else None

    diag = {
        "family": family, "objective": objective, "lam": lam, "lr": lr, "seed": seed,
        "steps": step, "n_params": iv.n_params(), "sec": round(time.time() - t0, 1),
        "vram_gb": (round(torch.cuda.max_memory_allocated() / 1e9, 2)
                    if dev.type == "cuda" else None),
        "loss0": losses[0], "loss_final": losses[-1], "loss_min": min(losses),
        "l_align_head": head_tail(aligns, True), "l_align_tail": head_tail(aligns, False),
        "reg_term_tail": head_tail(terms, False), "gate_mean_used": float(np.mean(gates_used)),
        # the design quantity: mean gate over the whole training corpus (not over steps)
        "gate_mean_corpus": float(np.mean(gates)), "loss_scale": loss_scale,
        "loss_trace_every20": [round(losses[i], 8) for i in range(0, len(losses), 20)],
        "grad_ckpt": grad_ckpt,
    }
    return iv, diag


def assert_distinct(ivs: dict, seed: int) -> dict:
    """Outcome-neutral check 4: arms trained with different objectives must differ.
    Bit-identical adapters are the signature of paper 1's voided-run gate bug."""
    flat = {k: iv.flat() for k, iv in ivs.items()}
    keys = sorted(flat)
    diffs = {}
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            d = float((flat[a] - flat[b]).norm())
            diffs["%s-%s" % (a, b)] = d
            if d == 0.0:
                raise SystemExit("REFUSING TO PROCEED: %s and %s adapters are bit-identical "
                                 "at seed %d (inert regularizer)" % (a, b, seed))
    return diffs
