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


def sidecar(train) -> str:
    return adapter_path(train)[:-3] + ".json"


def done(job, frozen: dict | None = None) -> bool:
    """A job is done if its output exists AND, when a frozen design is in force, was made
    under that design (so pilot outputs never stand in for confirmatory ones, and a
    re-freeze invalidates everything made under the old design)."""
    from .design import Train
    if isinstance(job, Train):
        path = sidecar(job)
        if not (os.path.exists(path) and os.path.exists(adapter_path(job))):
            return False
    else:
        path = cell_path(job)
        if not os.path.exists(path):
            return False
    if not frozen:
        return True
    obj = read_json(path)
    meta = obj.get("meta", obj)
    return meta.get("frozen_sha") == sha(frozen)


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ledger_records():
    """All ledger records; a line torn by a crash mid-append is skipped, never fatal."""
    path = os.path.join(K.OUT, "ledger.jsonl")
    if not os.path.exists(path):
        return []
    out = []
    for line in open(path, encoding="utf-8"):
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def adapter_shas(trains) -> list:
    return sorted(read_json(sidecar(t)).get("pt_sha256", "") for t in trains)


def distinct_recorded(model: str, family: str, seed: int, shas: list | None = None) -> bool:
    """A passing check-4 record exists for this group (and, if given, for these exact
    adapter files, so a retrained group is re-checked)."""
    for r in ledger_records():
        if (r.get("kind") == "distinct" and r.get("model") == model
                and r.get("family") == family and r.get("seed") == seed
                and r.get("min_diff", 0) > 0
                and (shas is None or r.get("shas") == shas)):
            return True
    return False


def exclusion_path(model: str, family: str, seed: int) -> str:
    return os.path.join(mdir(model, "excluded"), "%s__s%d.json" % (family, seed))


def excluded_seeds(model: str, family: str) -> set:
    d = mdir(model, "excluded")
    return {int(f.split("__s")[1][:-5]) for f in os.listdir(d)
            if f.startswith(family + "__s") and f.endswith(".json")}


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
