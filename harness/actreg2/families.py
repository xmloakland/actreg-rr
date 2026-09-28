"""The intervention families of paper 2 (plan §3.2), behind one interface.

F1  residual edit h' = h + B A h at the output of layer l* (paper 1's family), rank 8
F2  standard LoRA, rank 8, alpha 16, on q/k/v/o/gate/up/down of every decoder layer
F3  residual edit at rank 64 (exploratory; the advisor's "different rank")

In every family the alignment loss reads the residual stream at the output of layer l*
(the stream the frozen probe was fit on), so `Intervention.stash["h"]` always holds that
activation in fp32 with its autograd graph. For F1/F3 it is the *edited* activation (as in
paper 1); for F2 the edit is spread over the weights and the stash is the resulting stream.

Evaluation keeps LoRA unmerged: merging in fp16 and restoring is not exact, and an
unmerged adapter is numerically identical between training and evaluation.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from . import config as K
from .modeling import get_layers


class ResidualEdit(nn.Module):
    """Paper 1's LowRankReFT, unchanged: A ~ N(0, 1e-3), B = 0, so step 0 is the base."""

    def __init__(self, d_model: int, rank: int):
        super().__init__()
        self.A = nn.Linear(d_model, rank, bias=False)
        self.B = nn.Linear(rank, d_model, bias=False)
        nn.init.normal_(self.A.weight, std=1e-3)
        nn.init.zeros_(self.B.weight)

    def forward(self, h):
        return h + self.B(self.A(h))


class LoRALinear(nn.Module):
    """y = W x + (alpha / r) B A x, W frozen. Standard LoRA init: A Kaiming-uniform, B = 0."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base
        self.rank, self.scale = rank, alpha / rank
        dev = base.weight.device
        self.A = nn.Parameter(torch.empty(rank, base.in_features, device=dev))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank, device=dev))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        y = self.base(x)
        d = (x.float() @ self.A.t()) @ self.B.t()
        return y + (self.scale * d).to(y.dtype)


class Intervention:
    """One trainable (or loaded) intervention of a given family on a given model.

    Usage:  iv = Intervention(model, "F2", layer=probe.layer)
            with iv.active(): ... forward passes see the edit; iv.stash["h"] is the l* stream
    `active()` always restores the model on exit, including on exceptions. It is not
    re-entrant: do not nest `active()` of the same intervention.
    """

    def __init__(self, model, family: str, layer: int, seed: int | None = None):
        if family not in K.FAMILIES:
            raise ValueError("unknown family %r" % family)
        self.model, self.family, self.layer = model, family, layer
        self.spec = K.FAMILIES[family]
        self.kind = self.spec["kind"]
        self.stash: dict = {}
        self._handles, self._swapped = [], []
        dev = next(model.parameters()).device
        if seed is not None:
            torch.manual_seed(seed)
        if self.kind == "residual":
            self.module = ResidualEdit(model.config.hidden_size, self.spec["rank"]).float().to(dev)
            self.lora: dict[str, LoRALinear] = {}
        elif self.kind == "lora":
            self.module = None
            self.lora = {}
            for name, mod in model.named_modules():
                leaf = name.rsplit(".", 1)[-1]
                if leaf in self.spec["targets"] and isinstance(mod, nn.Linear):
                    self.lora[name] = LoRALinear(mod, self.spec["rank"], self.spec["alpha"])
            want = len(self.spec["targets"]) * model.config.num_hidden_layers
            if len(self.lora) != want:
                raise RuntimeError("LoRA wrapped %d modules, expected %d (%d targets x %d layers);"
                                   " this model's projection names differ from Qwen2's"
                                   % (len(self.lora), want, len(self.spec["targets"]),
                                      model.config.num_hidden_layers))
        else:
            raise ValueError(self.kind)

    # -- parameters ------------------------------------------------------------------
    def parameters(self):
        if self.kind == "residual":
            return list(self.module.parameters())
        return [p for m in self.lora.values() for p in (m.A, m.B)]

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def state(self) -> dict:
        if self.kind == "residual":
            return {"A": self.module.A.weight.detach().cpu(), "B": self.module.B.weight.detach().cpu()}
        return {n: {"A": m.A.detach().cpu(), "B": m.B.detach().cpu()} for n, m in self.lora.items()}

    def load(self, st: dict):
        with torch.no_grad():
            if self.kind == "residual":
                self.module.A.weight.copy_(st["A"])
                self.module.B.weight.copy_(st["B"])
            else:
                for n, m in self.lora.items():
                    m.A.copy_(st[n]["A"])
                    m.B.copy_(st[n]["B"])
        return self

    def flat(self) -> torch.Tensor:
        """All trainable values as one fp32 vector (for adapter-divergence checks)."""
        return torch.cat([p.detach().float().flatten().cpu() for p in self.parameters()])

    # -- attach / detach -------------------------------------------------------------
    def _set_submodule(self, name: str, new: nn.Module):
        parent_name, leaf = name.rsplit(".", 1)
        setattr(self.model.get_submodule(parent_name), leaf, new)

    def attach(self):
        if self._handles or self._swapped:
            return
        layer = get_layers(self.model)[self.layer]
        if self.kind == "residual":
            def hook(m, i, o):
                h0 = o[0] if isinstance(o, tuple) else o
                h = self.module(h0.float())
                self.stash["h"] = h
                h = h.to(h0.dtype)
                return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
        else:
            for name, lm in self.lora.items():
                self._set_submodule(name, lm)
                self._swapped.append(name)

            def hook(m, i, o):
                h0 = o[0] if isinstance(o, tuple) else o
                self.stash["h"] = h0.float()
                return None
        self._handles.append(layer.register_forward_hook(hook))

    def detach(self):
        for h in self._handles:
            h.remove()
        self._handles = []
        for name in self._swapped:
            self._set_submodule(name, self.lora[name].base)
        self._swapped = []
        self.stash.clear()

    class _Active:
        def __init__(self, iv):
            self.iv = iv

        def __enter__(self):
            self.iv.attach()
            return self.iv

        def __exit__(self, *a):
            self.iv.detach()

    def active(self):
        return Intervention._Active(self)


def save(iv: Intervention, path: str, meta: dict):
    """Atomic: a crash mid-write never leaves a truncated file that counts as done."""
    import os
    tmp = path + ".tmp"
    torch.save({"family": iv.family, "layer": iv.layer, "state": iv.state(), "meta": meta}, tmp)
    os.replace(tmp, path)


def load(model, path: str) -> Intervention:
    d = torch.load(path, map_location="cpu", weights_only=False)
    iv = Intervention(model, d["family"], d["layer"])
    iv.load(d["state"])
    iv.meta = d.get("meta", {})
    return iv
