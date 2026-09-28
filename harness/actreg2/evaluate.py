"""Evaluation cells: the 66-task bench under a prompt, with or without an intervention.

Also the dev-split criterion used for calibration, and the in-context data control
(plan §3.3): the directive or neutral template preceded by INCONTEXT_K fixed
behavior-preserving training pairs, chosen once with INCONTEXT_SEED.
"""
from __future__ import annotations

import json
import random

import numpy as np
import torch

from . import config as K
from .modeling import generate_batch, log
from .scoring import score_dev, score_generation


def _gen(tok, model, prompts, max_new, bs, iv=None, max_len=K.MAX_TOK, decoding=None):
    outs = []
    kw = {"max_len": max_len, "expected_decoding": decoding}
    for i in range(0, len(prompts), bs):
        chunk = prompts[i:i + bs]
        if iv is None:
            outs += generate_batch(tok, model, chunk, max_new, **kw)
        else:
            with iv.active(), torch.no_grad():
                outs += generate_batch(tok, model, chunk, max_new, **kw)
    return outs


def eval_bench(tok, model, tasks, template: str, *, iv=None, bs: int, max_new=K.GEN_EXEC,
               prefix: str = "", label: str = "", decoding=None) -> list:
    prompts = [prefix + template.format(code=t["source"]) for t in tasks]
    max_len = K.MAX_TOK_INCONTEXT if prefix else K.MAX_TOK
    texts = _gen(tok, model, prompts, max_new, bs, iv, max_len=max_len, decoding=decoding)
    recs = []
    for t, text in zip(tasks, texts):
        s = score_generation(text, t["source"], t["prim_before"], t["mean_before"], t["test"])
        recs.append({"id": t["name"], "difficulty": t["difficulty"], **s})
    log("  %s: pass %.3f joint %.3f parse %.3f" % (
        label, np.mean([r["test_pass"] for r in recs]), np.mean([r["joint"] for r in recs]),
        np.mean([r["parses"] for r in recs])))
    return recs


def eval_dev(tok, model, dev_rows, template: str, *, iv=None, bs: int,
             max_new=K.GEN_DEV, decoding=None) -> dict:
    texts = _gen(tok, model, [template.format(code=r["before_code"]) for r in dev_rows],
                 max_new, bs, iv, decoding=decoding)
    sc = [score_dev(t, r) for t, r in zip(texts, dev_rows)]
    reds = [s["mean_red"] for s in sc if s["mean_red"] is not None]
    return {"joint": float(np.mean([s["joint"] for s in sc])),
            "mean_red": float(np.mean(reds)) if reds else -1e9, "n": len(dev_rows)}


def summarize(recs: list) -> dict:
    reds = [r["mean_red"] for r in recs if r["mean_red"] is not None]
    return {"n": len(recs), "pass": float(np.mean([r["test_pass"] for r in recs])),
            "joint": float(np.mean([r["joint"] for r in recs])),
            "parses": float(np.mean([r["parses"] for r in recs])),
            "mean_red": float(np.mean(reds)) if reds else None}


def incontext_prefix(train_rows: list) -> tuple[str, list]:
    """Fixed k-shot prefix of behavior-preserving pairs. Returns (prefix, chosen indices)."""
    rng = random.Random(K.INCONTEXT_SEED)
    idx = sorted(rng.sample(range(len(train_rows)), K.INCONTEXT_K))
    parts = []
    for i in idx:
        r = train_rows[i]
        parts.append(K.PROMPT_TRAIN.format(code=r["before_code"]) + r["after_code"].rstrip()
                     + "\n\n")
    return "".join(parts), idx


def strip_gen(recs: list) -> list:
    return [{k: v for k, v in r.items() if k != "gen"} for r in recs]


def dump(path: str, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f)
    import os
    os.replace(tmp, path)
