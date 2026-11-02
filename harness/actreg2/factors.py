"""EXPLORATORY round-3 factor studies for the configuration paper (S4 and S5; K RQ1).

    python -m actreg2.factors --dry-run [--study s4] [--seeds 700,701]   # jobs, GPU-hours
    python -m actreg2.factors --smoke all            # GPU: measure s4 / lora / layer / fullft cells
    python -m actreg2.factors --study s4 --max-hours 10 [--seeds 700,701]
    python -m actreg2.factors --status

Studies, cells and keys: `actreg2.factors_jobs`. Training loop and the new trainables
(one-layer and full fine-tuning): `actreg2.factors_train`, `actreg2.factors_full`. Session,
storage, log and executor: `actreg2.factors_run`.

Nothing here is part of the registered design. It reads the frozen design (decoding, model
revisions, the F2 loss scale) and never writes it; seeds 700-702 (default 700,701: the third
seed is added later with --seeds 702 or --seeds 700,701,702 when the parent's frozen rule
says so); output ACTREG2_OUT, else <repo>/runs_factors, refusing runs, runs_confirm,
runs_confirm2, runs_s1b, runs_next and the actreg_rr_locus checkout. Every invocation that
trains or evaluates writes <OUT>/logs/factors_<time>.log: the command, the commit, torch /
transformers / bitsandbytes versions and the GPU first, one line per finished unit, and an
END line with the exit code (0 all done, 3 stopped with work remaining).

--smoke runs real-size cells (200 steps, the 36 test tasks) into <OUT>/smoke/<time>, then writes the
measured seconds per example and per task to <OUT>/costs/costs_<time>.json; --dry-run and
--max-hours use them in place of the priors. `--smoke fullft` also writes the gate record
of the full fine-tuning arm, which `--study fullft` requires.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

from . import config as K
from . import design as D
from . import factors_jobs as J
from . import factors_run as FR
from . import store as S

SMOKE_CHOICES = ("s4", "lora", "layer", "fullft")


# =========================================================================== n_params
def meta_model(model_key: str, frozen: dict):
    """The model's architecture on the meta device (config only, no weights)."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM
    rev = (frozen or {}).get("revisions", {}).get(model_key)
    cfg = AutoConfig.from_pretrained(J.model_hf(model_key), revision=rev)
    with torch.device("meta"):
        return AutoModelForCausalLM.from_config(cfg, dtype=torch.float16)


def n_params_of(model, model_key: str, spec: J.FSpec) -> int:
    from . import factors_train as FT
    if spec.kind == "full":
        return sum(p.numel() for p in model.parameters())
    return FT.build_iv(model, spec, J.read_layer(model_key)).n_params()


def level_params(study: str, frozen: dict) -> dict:
    """{level: {model: [distinct n_params]}} computed on meta-device models."""
    out: dict = {}
    by_model: dict = {}
    for c in J.cells(study):
        by_model.setdefault(c.model, []).append(c)
    for m, cs in by_model.items():
        try:
            mm = meta_model(m, frozen)
        except Exception as e:                       # config not cached and no network
            out.setdefault("_error", {})[m] = str(e)[:200]
            continue
        for c in cs:
            n = n_params_of(mm, m, c.spec)
            lv = out.setdefault("%s %s" % (c.level, c.spec.tag), {}).setdefault(m, [])
            if n not in lv:
                lv.append(n)
        del mm
    return out


# =========================================================================== dry run
def dry_run(studies, seeds, frozen: dict, params: bool = True, names=None) -> dict:
    costs = J.Costs(J.load_measured(K.OUT))
    out = {"output": K.OUT, "seeds": list(seeds), "studies": {}}
    for st in studies:
        js = J.jobs(st, seeds, names=names)
        left = FR.pending(js)
        cs = J.cells(st)
        rec = {"cells": len(cs), "levels": sorted({c.level for c in cs}),
               "parts": list(J.PARTS[st]), **costs.estimate(js), "remaining": costs.estimate(left),
               "by_model": {m: costs.estimate([j for j in js if j.model == m])
                            for m in dict.fromkeys(c.model for c in cs)},
               "by_level": {}}
        for lv in rec["levels"]:
            specs = {(c.model, c.spec) for c in cs if c.level == lv}
            lj = [j for j in js if (isinstance(j, J.FTrain) and (j.model, j.spec) in specs)
                  or (isinstance(j, J.FEval) and j.train is not None
                      and (j.model, j.train.spec) in specs)]
            rec["by_level"][lv] = costs.estimate(lj)
        if set(seeds) != set(J.SEEDS_ALL):
            rec["with_third_seed"] = costs.estimate(J.jobs(st, J.SEEDS_ALL))
        if params:
            rec["n_params"] = level_params(st, frozen)
        out["studies"][st] = rec
    allj = []
    for st in studies:
        allj += J.jobs(st, seeds, names=names)
    uniq = list({j.key: j for j in allj}.values())
    out["total_unique_jobs"] = costs.estimate(uniq)
    out["cost_sources"] = dict(sorted(costs.sources.items()))
    return out


# =========================================================================== smoke
def _smoke_jobs(which: str) -> list:
    m = "qwen3b"
    L = J.read_layer(m)
    spec = {"s4": J.FSpec("F1", 1e-3, layer=L), "lora": J.FSpec("F2", 3e-4),
            "layer": J.FSpec("layer", 1e-5, layer=L)}[which]
    t = J.FTrain(m, spec, 700)
    return [t] + [J.FEval(m, t, pr, "T") for pr in J.PROMPTS]


def _measure(js: list, measured: dict, record: dict, name: str):
    t = js[0]
    side = S.read_json(FR.sidecar(t))
    d = side["diag"]
    pt = d["points"][str(max(int(k) for k in d["points"]))]
    dsec = pt.get("diag_sec", 0.0)
    k = "%s|%s" % (t.model, t.spec.kind)
    measured.setdefault("train_sec_per_example", {})[k] = (d["sec"] - dsec) / d["examples_seen"]
    if dsec:
        measured.setdefault("diag_point_sec", {})[t.model] = dsec
    cells = [S.read_json(FR.cell_path(e)) for e in js[1:]]
    measured.setdefault("eval_sec_per_task", {})[k] = (
        sum(c["meta"]["sec"] for c in cells) / sum(c["meta"]["n_tasks"] for c in cells))
    record[name] = {"train_key": t.key, "train_sec": d["sec"], "diag_point_sec": dsec,
                    "vram_gb": d["vram_gb"], "n_params": d["n_params"],
                    "loss0": d["loss0"], "loss_final": d["loss_final"],
                    "edit_norm": pt["edit_norm"], "precision": d.get("precision"),
                    "evals": {c["meta"]["job"]["prompt"]: {"sec": c["meta"]["sec"],
                                                            **c["summary"]} for c in cells}}


def smoke(which: list, frozen: dict, log, main_out: str) -> dict:
    from . import factors_full as FF
    K.OUT = os.path.join(main_out, "smoke", time.strftime("%Y%m%d-%H%M%S"))
    session = FR.FxSession(frozen, log)
    session.gpu_smoke, session.main_out = True, main_out
    measured, record = {}, {}
    try:
        for w in which:
            if w == "fullft":
                g = FF.smoke_full(session, main_out)
                record["fullft"] = g
                if g.get("fits") and g.get("train_sec"):
                    t = J.FTrain(J.FULL_MODEL, J.FSpec("full", g["lr"]), g["seed"])
                    _measure([t] + [J.FEval(t.model, t, pr, "T") for pr in J.PROMPTS],
                             measured, record, "fullft_cells")
                    base = [S.read_json(FR.cell_path(J.FEval(t.model, None, pr, "T")))
                            for pr in J.PROMPTS]
                    measured.setdefault("eval_sec_per_task", {})["%s|base" % t.model] = (
                        sum(c["meta"]["sec"] for c in base) / sum(c["meta"]["n_tasks"] for c in base))
                continue
            js = _smoke_jobs(w)
            FR.execute(js, session, J.Costs())
            _measure(js, measured, record, w)
    finally:
        session.release()
        K.OUT = main_out
    d = os.path.join(main_out, "costs")
    os.makedirs(d, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    FR.write_new(os.path.join(d, "costs_%s.json" % stamp), measured)
    FR.write_new(os.path.join(d, "smoke_%s.json" % stamp), record)
    log.line("SMOKE measured %s" % json.dumps(measured))
    return {"measured": measured, "record": record}


# =========================================================================== CLI
def _parse(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--study", choices=J.STUDIES)
    ap.add_argument("--seeds", help="comma-separated subset of 700,701,702 (default 700,701)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-params", action="store_true", help="dry run without n_params")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--max-hours", type=float)
    ap.add_argument("--cells-from", help="JSON list of cell names to run (factors_report --cells)")
    ap.add_argument("--smoke", nargs="+", choices=SMOKE_CHOICES + ("all",))
    return ap, ap.parse_args(argv)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ap, a = _parse(argv)
    out = FR.resolve_out()
    seeds = J.parse_seeds(a.seeds)
    studies = [a.study] if a.study else list(J.STUDIES)
    if a.dry_run or a.status:
        frozen = D.load_frozen(required=False)
        res = (dry_run(studies, seeds, frozen, not a.no_params, _names(a)) if a.dry_run
               else {st: FR.status(st, seeds) for st in studies})
        print(json.dumps(res, indent=1))
        return res
    if not (a.smoke or a.study):
        ap.error("give --study, --smoke, --dry-run or --status")
    frozen = D.load_frozen(required=True)
    log = FR.Log(out, argv)
    code, extra, res = 1, "", None
    try:
        res = _run(a, frozen, log, out, seeds)
        code = 3 if (not a.smoke and res["remaining"]) else 0
        extra = json.dumps(res)[:2000] if not a.smoke else "smoke done"
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else 1
        extra = str(e)[:500]
        raise
    except BaseException as e:
        code, extra = 1, repr(e)[:500]
        raise
    finally:
        log.end(code, extra)
    if code:
        sys.exit(code)
    return res


def _names(a):
    if not a.cells_from:
        return None
    with open(a.cells_from, encoding="utf-8") as f:
        return set(json.load(f))


def _run(a, frozen: dict, log, out: str, seeds) -> dict:
    if a.smoke:
        which = list(SMOKE_CHOICES) if "all" in a.smoke else a.smoke
        return smoke(which, frozen, log, out)
    if a.study == "fullft":
        from . import factors_full as FF
        FF.require_gate(out)
    js = J.jobs(a.study, seeds, names=_names(a))
    costs = J.Costs(J.load_measured(out))
    est = costs.estimate(FR.pending(js))
    log.line("study %s seeds %s: %d jobs, %d remaining (%d train, %d eval), about %.1f GPU-h"
             % (a.study, list(seeds), len(js), est["train"] + est["eval"], est["train"],
                est["eval"], est["gpu_hours"]))
    session = FR.FxSession(frozen, log)
    session.main_out = out
    return FR.execute(js, session, costs, a.max_hours)

if __name__ == "__main__":
    main()
