"""Model loading, decoder-layer lookup, the frozen probe, and pinned greedy generation.

Decoding is pinned in code (ENVIRONMENT.md of paper 1): a checkpoint can ship a non-unit
`repetition_penalty` that applies even under greedy decoding, which silently perturbed one
of paper 1's runs. `pin_decoding` overwrites the model's generation config and
`assert_decoding_pinned` is called before every evaluation cell.
"""
from __future__ import annotations

import os
import time

import numpy as np
import torch
import torch.nn as nn

from . import config as K


def log(*a):
    print("[%s]" % time.strftime("%H:%M:%S"), *a, flush=True)


def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def get_layers(model) -> nn.ModuleList:
    for path in ("model.layers", "transformer.h", "gpt_neox.layers"):
        obj, ok = model, True
        for part in path.split("."):
            if hasattr(obj, part):
                obj = getattr(obj, part)
            else:
                ok = False
                break
        if ok and isinstance(obj, (list, nn.ModuleList)):
            return obj
    raise RuntimeError("could not locate decoder layers")


PINNED = {"do_sample": False, "num_beams": 1, "repetition_penalty": 1.0,
          "no_repeat_ngram_size": 0, "temperature": None, "top_p": None, "top_k": None}


def pin_decoding(model, tok):
    from transformers import GenerationConfig
    gc = GenerationConfig(**PINNED)
    gc.pad_token_id = tok.pad_token_id
    gc.eos_token_id = tok.eos_token_id
    model.generation_config = gc


def assert_decoding_pinned(model):
    gc = model.generation_config
    for k, v in PINNED.items():
        got = getattr(gc, k, None)
        if got != v:
            raise SystemExit("REFUSING TO GENERATE: generation_config.%s = %r, pinned %r"
                             % (k, got, v))


def load_model(model_key: str, dtype: str = K.DTYPE):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    hf = K.MODELS[model_key]["hf"]
    log("loading", hf)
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


class Probe:
    """Frozen logistic probe in standardized space (paper 1 §3.2). Never re-fit."""

    def __init__(self, model_key: str | None = None, npz: str | None = None):
        path = npz or os.path.join(K.PROBES, model_key + ".npz")
        d = np.load(path)
        self.path = path
        self.w = torch.tensor(d["w"], dtype=torch.float32)
        self.b = float(d["b"])
        self.mu = torch.tensor(d["scaler_mean"], dtype=torch.float32)
        self.sd = torch.tensor(d["scaler_scale"], dtype=torch.float32)
        self.tau_frozen = float(d["youden_tau"])
        self.l_star = int(d["l_star"])           # hidden_states index
        self.layer = self.l_star - 1             # decoder layer whose OUTPUT is hs[l_star]

    def to(self, dev):
        self.w, self.mu, self.sd = self.w.to(dev), self.mu.to(dev), self.sd.to(dev)
        return self

    def z(self, h):
        return (h.float() - self.mu) / self.sd

    def score(self, h):
        return self.z(h) @ self.w + self.b


@torch.no_grad()
def generate_batch(tok, model, prompts, max_new: int) -> list[str]:
    """Left-padded batched greedy generation (paper 1 `generate_batch`)."""
    assert_decoding_pinned(model)
    old = tok.padding_side
    tok.padding_side = "left"
    try:
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True,
                  max_length=K.MAX_TOK).to(model.device)
        out = model.generate(**enc, max_new_tokens=max_new,
                             generation_config=model.generation_config)
        n = enc["input_ids"].shape[1]
        return [tok.decode(out[i, n:], skip_special_tokens=True) for i in range(len(prompts))]
    finally:
        tok.padding_side = old
