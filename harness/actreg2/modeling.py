"""Model loading, decoder-layer lookup, the frozen probe, and greedy generation.

Decoding follows what paper 1's archived code actually did, not what its ENVIRONMENT.md
says. `p3_exp/common.py::generate_batch` passes only `do_sample=False` and `pad_token_id`, so
every paper-1 number was generated with the checkpoint's own `generation_config.json`
(including any non-unit `repetition_penalty`, which applies even under greedy decoding,
and the checkpoint's full EOS list). Paper 2 does the same: `pin_decoding` keeps the
checkpoint's configuration and forces only greedy search, `decoding_snapshot` records the
resolved values, the frozen design stores that snapshot, and `assert_decoding_pinned`
checks it before every generation. The pilot's `decode` item regenerates paper 1's archived
base-model cells on bench v3 to confirm the match end to end.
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


FORCED = {"do_sample": False, "num_beams": 1}
SNAPSHOT_KEYS = ("do_sample", "num_beams", "repetition_penalty", "no_repeat_ngram_size",
                 "length_penalty", "temperature", "top_p", "top_k", "eos_token_id",
                 "pad_token_id", "bos_token_id")


def pin_decoding(model, tok):
    """Keep the checkpoint's generation config (as paper 1 did); force greedy search only."""
    gc = model.generation_config
    for k, v in FORCED.items():
        setattr(gc, k, v)
    gc.pad_token_id = tok.pad_token_id      # paper 1 passed the tokenizer's pad id explicitly
    if gc.eos_token_id is None:
        gc.eos_token_id = tok.eos_token_id
    model._actreg2_decoding = decoding_snapshot(model)


def decoding_snapshot(model) -> dict:
    gc = model.generation_config
    out = {}
    for k in SNAPSHOT_KEYS:
        v = getattr(gc, k, None)
        out[k] = list(v) if isinstance(v, (list, tuple)) else v
    return out


def assert_decoding_pinned(model, expected: dict | None = None):
    """The live config must equal the snapshot taken at load (and the frozen one, if given)."""
    now = decoding_snapshot(model)
    for ref, what in ((getattr(model, "_actreg2_decoding", None), "load-time snapshot"),
                      (expected, "frozen design")):
        if ref is not None and now != ref:
            diff = {k: (now.get(k), ref.get(k)) for k in set(now) | set(ref)
                    if now.get(k) != ref.get(k)}
            raise SystemExit("REFUSING TO GENERATE: decoding differs from the %s: %s"
                             % (what, diff))
    if now["do_sample"] or now["num_beams"] != 1:
        raise SystemExit("REFUSING TO GENERATE: decoding is not greedy: %s" % now)


def load_model(model_key: str, dtype: str = K.DTYPE, revision: str | None = None):
    """revision: a Hub commit hash; the frozen design records the one first used."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    hf = K.MODELS[model_key]["hf"]
    log("loading", hf, "@", revision or "default")
    tok = AutoTokenizer.from_pretrained(hf, revision=revision)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(hf, dtype=getattr(torch, dtype),
                                                 device_map=device(), revision=revision)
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


def model_revision(model) -> str | None:
    return getattr(model.config, "_commit_hash", None)


class PromptTooLong(RuntimeError):
    pass


@torch.no_grad()
def generate_batch(tok, model, prompts, max_new: int, max_len: int = K.MAX_TOK,
                   expected_decoding: dict | None = None) -> list[str]:
    """Left-padded batched greedy generation (paper 1 `generate_batch`).

    Paper 1 truncated prompts to MAX_TOK silently; a truncated prompt loses the task code
    and the answer cue, so here any prompt longer than max_len is an error, not a cut."""
    assert_decoding_pinned(model, expected_decoding)
    lens = [len(tok(p)["input_ids"]) for p in prompts]
    if max(lens) > max_len:
        raise PromptTooLong("prompt of %d tokens exceeds max_len %d" % (max(lens), max_len))
    old = tok.padding_side
    tok.padding_side = "left"
    try:
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True,
                  max_length=max_len).to(model.device)
        out = model.generate(**enc, max_new_tokens=max_new,
                             generation_config=model.generation_config)
        n = enc["input_ids"].shape[1]
        return [tok.decode(out[i, n:], skip_special_tokens=True) for i in range(len(prompts))]
    finally:
        tok.padding_side = old
