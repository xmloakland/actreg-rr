"""On-disk layout of a run tree (default <repo>/runs, override with ACTREG2_OUT).

runs/<model>/adapters/<train key>.pt      trained interventions (never committed)
runs/<model>/cells/<eval key>.json        {"meta": ..., "summary": ..., "recs": [...]}
runs/<model>/taus.json                    base-model gate scores and bisected taus
runs/ledger.jsonl                         one line per finished job, append-only
"""
from __future__ import annotations

import hashlib
import json
import os
import time

from . import config as K


def mdir(model: str, sub: str) -> str:
    p = os.path.join(K.OUT, model, sub)
    os.makedirs(p, exist_ok=True)
    return p


def adapter_path(train) -> str:
    return os.path.join(mdir(train.model, "adapters"), train.key + ".pt")


def cell_path(ev) -> str:
    return os.path.join(mdir(ev.model, "cells"), ev.key + ".json")


def done(job) -> bool:
    from .design import Train
    return os.path.exists(adapter_path(job) if isinstance(job, Train) else cell_path(job))


def write_json(path: str, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def read_json(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def ledger(rec: dict):
    os.makedirs(K.OUT, exist_ok=True)
    rec = {"t": time.strftime("%Y-%m-%dT%H:%M:%S"), **rec}
    with open(os.path.join(K.OUT, "ledger.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]
