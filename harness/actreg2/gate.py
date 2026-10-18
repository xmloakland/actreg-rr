"""The probe gate g(x) = sigmoid(KAPPA * (tau - s(x))), with tau set by bisection.

Paper 1's gate-rate sweep (confirmatory/diagnostics/gate_sweep) established that tau enters
training only through the gate vector and that the gate mean is strictly increasing in tau,
so a target gate rate fully specifies the tau degree of freedom. Paper 2 fixes the RATE
(0.19 selective, 0.93 saturated) instead of re-fitting tau, because re-fitting put all four
models into the saturated regime (earlier design memo, §2.1).

s(x) is computed once per training pair from the UN-intervened model on the prompt-wrapped
input (`PROMPT_TRAIN`), exactly as paper 1's `precompute_gates` does: the gate depends only
on the base model, so one tau gives the same gate vector in every family.
"""
from __future__ import annotations

import numpy as np
import torch

from . import config as K
from .modeling import get_layers, log

GATE_INERT_MEAN = 0.05


class GateCollapseError(RuntimeError):
    pass


@torch.no_grad()
def base_scores(tok, model, rows, probe) -> np.ndarray:
    layer = get_layers(model)[probe.layer]
    buf = {}

    def hook(m, i, o):
        buf["h"] = (o[0] if isinstance(o, tuple) else o)[0, -1, :].float()
    h = layer.register_forward_hook(hook)
    out = []
    try:
        for r in rows:
            enc = tok(K.PROMPT_TRAIN.format(code=str(r["before_code"])), return_tensors="pt",
                      truncation=True, max_length=K.MAX_TOK).to(model.device)
            model(**enc)
            out.append(float(probe.score(buf["h"]).item()))
    finally:
        h.remove()
    return np.asarray(out, dtype=np.float64)


def gates_at(scores: np.ndarray, tau: float) -> np.ndarray:
    """Computed in float64 (paper 1's gate sweep showed fp32/fp64 give identical adapters)."""
    return 1.0 / (1.0 + np.exp(-K.KAPPA * (tau - np.asarray(scores, dtype=np.float64))))


def tau_for_target(scores: np.ndarray, target: float, lo: float = -60.0, hi: float = 60.0,
                   iters: int = 200) -> float:
    """mean(g) is strictly increasing in tau, so plain bisection (as in the gate sweep)."""
    if not 0.0 < target < 1.0:
        raise ValueError("target gate rate must be in (0, 1)")
    f = lambda t: float(gates_at(scores, t).mean()) - target
    while f(lo) > 0:
        lo -= 60.0
    while f(hi) < 0:
        hi += 60.0
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if f(mid) < 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def assert_gate_healthy(gates, *, tau: float, target: float | None = None,
                        context: str = "") -> dict:
    """Paper 1's hard guard plus paper 2's outcome-neutral check 3 (achieved rate on target)."""
    g = np.asarray(gates, dtype=float)
    st = {"mean": float(g.mean()), "std": float(g.std()), "min": float(g.min()),
          "max": float(g.max()), "n": int(g.size), "tau": float(tau), "target": target}
    if st["mean"] < GATE_INERT_MEAN or st["max"] < GATE_INERT_MEAN:
        raise GateCollapseError("GATE COLLAPSE [%s]: mean(g)=%.3g max(g)=%.3g tau=%.4f. "
                                "REFUSING TO TRAIN." % (context, st["mean"], st["max"], tau))
    if target is not None and abs(st["mean"] - target) > K.GATE_TOL:
        raise GateCollapseError("GATE OFF TARGET [%s]: achieved %.4f vs target %.2f (tol %.2f)"
                                % (context, st["mean"], target, K.GATE_TOL))
    if st["mean"] > 0.95:
        log("note [%s]: gate saturated (mean %.3f); intended only for the 'sat' arm" %
            (context, st["mean"]))
    return st


def plan_taus(scores: np.ndarray) -> dict:
    """{gate label: {tau, achieved}} for every target in the design."""
    out = {}
    for lab, tgt in K.GATE_TARGETS.items():
        tau = tau_for_target(scores, tgt)
        out[lab] = {"target": tgt, "tau": tau, "achieved": float(gates_at(scores, tau).mean())}
    return out
