"""Pilot (plan §8): allowed before Stage 1, reported as a pilot, never part of the sample.

    python -m actreg2.pilot --item sd         # F1, 6 pilot seeds, all gate cells, bench v3
    python -m actreg2.pilot --item f2feas     # F2 on the dev split, 3 seeds
    python -m actreg2.pilot --item f2calib    # F2 lambda x lr grid on dev (paper 1's rule)
    python -m actreg2.pilot --item rq3calib   # per-model lambda on dev at the selective rate
    python -m actreg2.pilot --item fitcheck   # one full-fine-tune step: does it fit 24 GB?
    python -m actreg2.pilot --item all        # all of the above, in that order
    python -m actreg2.pilot --report          # SDs -> sample size, writes runs/pilot_report.json

Pilot seeds (50-55, 60-62) and calibration seed 0 are disjoint from the confirmatory seeds
(100+). The F2 feasibility and calibration runs touch only the dev split, so no F2 outcome
on the bench exists before the Stage-1 submission.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

from . import config as K
from . import design as D
from . import store as S
from .run import SMOKE, Session, execute


# --------------------------------------------------------------------------- calibration
def _select(grid_rows: list) -> dict:
    """argmax (dev joint, dev mean_red); ties -> grid order (paper 1's calibration rule)."""
    best = max(grid_rows, key=lambda r: (r["joint"], r["mean_red"]))
    ties = [r for r in grid_rows if (r["joint"], r["mean_red"]) == (best["joint"], best["mean_red"])]
    return {"chosen": ties[0], "ties": ties, "grid": grid_rows}


def calibrate(session: Session, model: str, family: str, lams, lrs) -> dict:
    rows = []
    for lam in lams:
        for lr in lrs:
            t = D.Train(model, family, "probe", "sel", float(lam), float(lr), K.SEEDS["calib"][0])
            e = D.Eval(model, t.key, "neutral", "dev")
            execute([t, e], session)
            summ = S.read_json(S.cell_path(e))["summary"]
            rows.append({"lambda": float(lam), "lr": float(lr), **summ})
            print("[calib] %s %s lam=%g lr=%g -> dev joint %.3f mean_red %+.3f"
                  % (model, family, lam, lr, summ["joint"], summ["mean_red"]), flush=True)
    sel = _select(rows)
    out = {"model": model, "family": family, "rule": "argmax(dev joint, dev mean_red); ties by "
           "grid order (lambda outer, lr inner)", "smoke": SMOKE, **sel}
    S.write_json(os.path.join(S.mdir(model, ""), "calib_%s.json" % family), out)
    return out


# --------------------------------------------------------------------------- fit check
def fitcheck(model, examples, steps: int = 1) -> dict:
    """One full-fine-tune step (every weight trainable) with gradient checkpointing and an
    8-bit optimizer if bitsandbytes is present. Measures peak memory; trains nothing kept."""
    import torch
    dev = model.device
    params = list(model.parameters())
    for p in params:
        p.requires_grad_(True)
    opt_name = "torch.optim.Adam"
    try:
        import bitsandbytes as bnb          # noqa: F401
        opt = bnb.optim.AdamW8bit(params, lr=1e-5)
        opt_name = "bitsandbytes.AdamW8bit"
    except Exception:
        opt = torch.optim.Adam(params, lr=1e-5)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    res = {"optimizer": opt_name, "ok": False, "error": None}
    try:
        for i in range(steps):
            ids, labels = examples[i % len(examples)]
            opt.zero_grad()
            model(input_ids=ids, labels=labels).loss.backward()
            opt.step()
        res["ok"] = True
    except RuntimeError as e:                 # CUDA OOM surfaces as RuntimeError
        res["error"] = str(e).splitlines()[0][:300]
    finally:
        model.gradient_checkpointing_disable()
        model.eval()
        for p in params:
            p.requires_grad_(False)
        del opt
    if dev.type == "cuda":
        res["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        res["card_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
        res["fits"] = bool(res["ok"] and res["peak_gb"] < 0.95 * res["card_gb"])
    else:
        res["peak_gb"], res["fits"] = None, bool(res["ok"])
    res["note"] = ("measurement only; the model weights were modified by the step and the "
                   "process must not be reused for evaluation")
    return res


# --------------------------------------------------------------------------- report
def _load_power():
    sys.path.insert(0, os.path.join(K.REPO, "stage1", "analysis"))
    import power as P
    return P


def pilot_values(model: str = K.PRIMARY_MODEL) -> dict:
    """{cell label: {seed: neutral pass}} from the pilot 'sd' cells."""
    out = {}
    for s in K.SEEDS["pilot"]:
        for obj, gate in (("task", None), ("probe", "sel"), ("probe", "sat"),
                          ("sham", "sel"), ("sham", "sat")):
            lam = 0.0 if obj == "task" else K.F1_LAMBDA
            t = D.Train(model, "F1", obj, gate, lam, K.F1_LR, s)
            p = S.cell_path(D.Eval(model, t.key, "neutral"))
            if os.path.exists(p):
                c = S.read_json(p)
                if c["meta"].get("smoke") and not SMOKE:
                    raise SystemExit("REFUSING: smoke cell in pilot report: %s" % p)
                out.setdefault("%s_%s" % (obj, gate or "na"), {})[s] = c["summary"]["pass"]
    return out


def report(n_floor: int = 48) -> dict:
    P = _load_power()
    v = pilot_values()
    need = ("task_na", "probe_sel", "probe_sat", "sham_sel", "sham_sat")
    if not all(k in v for k in need):
        raise SystemExit("pilot 'sd' cells incomplete: have %s" % sorted(v))
    seeds = sorted(set.intersection(*[set(v[k]) for k in need]))
    arr = {k: np.array([v[k][s] for s in seeds]) for k in need}
    contrasts = {
        "anchor": arr["probe_sel"] - arr["task_na"],
        "placebo_sel": arr["probe_sel"] - arr["sham_sel"],
        "did": (arr["probe_sel"] - arr["probe_sat"]) - (arr["sham_sel"] - arr["sham_sat"]),
    }
    alpha = K.ALPHA / 5
    out = {"seeds": seeds, "n": len(seeds), "alpha": alpha, "contrasts": {}}
    for k, d in contrasts.items():
        sd = float(d.std(ddof=1)) if len(d) > 1 else float("nan")
        out["contrasts"][k] = {"mean": float(d.mean()), "sd": sd,
                               "sd_upper80": P.sd_upper(sd, len(d)), "values": d.tolist()}
    sd_anchor = out["contrasts"]["anchor"]["sd_upper80"]
    sd_did = out["contrasts"]["did"]["sd_upper80"]
    # Directive-prompt SD (H3, H5) is not re-estimated by the pilot: paper 1's value pooled
    # over its sources (df = 7 + 4 x 2 = 15), taken at the same one-sided 80% upper bound.
    pw = json.load(open(os.path.join(K.REPO, "stage1", "analysis", "results", "power.json")))
    sd_dir = P.sd_upper(pw["pooled_sd"]["family: task-only - prompt-only, directive joint"], 16)
    req = {
        "H1": P.n_required(K.SESOI["H1"], sd_anchor, alpha=alpha),
        # H2 pools two families: runs per family = half the pooled requirement
        "H2": math.ceil((P.n_required(K.SESOI["H2"], sd_did, alpha=alpha) or 10**6) / 2),
        "H3": P.n_required(K.SESOI["H3"], sd_dir, alpha=alpha),
        "H4": P.tost_n_required(math.sqrt(2) * sd_anchor, K.SESOI["H4"], alpha=alpha),
        "H5": P.tost_n_required(math.sqrt(2) * sd_dir, K.SESOI["H5"], alpha=alpha),
    }
    out["planning_sd"] = {"anchor_ub80": sd_anchor, "did_ub80": sd_did, "directive_ub80": sd_dir}
    out["required_per_family"] = req
    worst = max((x if x is not None else 10**6) for x in req.values())
    out["n_confirm"] = int(max(n_floor, worst))
    out["n_floor"] = n_floor
    out["binding"] = [h for h, x in req.items() if (x or 10**6) == worst]
    out["smoke"] = SMOKE
    S.write_json(os.path.join(K.OUT, "pilot_report.json"), out)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--item", choices=["sd", "f2feas", "f2calib", "rq3calib", "fitcheck", "all"])
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if a.report:
        print(json.dumps(report(), indent=1))
        return
    items = ["sd", "f2feas", "f2calib", "rq3calib", "fitcheck"] if a.item == "all" else [a.item]
    if a.dry_run:
        for it in items:
            if it in ("sd", "f2feas"):
                jobs = D.pilot_jobs(it)
                print(it, D.estimate([j for j in jobs if not S.done(j)]))
            elif it == "f2calib":
                print(it, {"train": 12, "eval_dev": 12})
            elif it == "rq3calib":
                print(it, {"train": 12, "eval_dev": 12, "models": 3})
            else:
                print(it, "one training step")
        return
    session = Session(frozen=None)
    for it in items:
        print("[pilot] ===", it, flush=True)
        if it in ("sd", "f2feas"):
            print(execute(D.pilot_jobs(it), session), flush=True)
        elif it == "f2calib":
            print(json.dumps(calibrate(session, K.PRIMARY_MODEL, "F2", K.F2_LAMBDA_GRID,
                                       K.F2_LR_GRID)["chosen"]), flush=True)
        elif it == "rq3calib":
            for m in ("qwen7b", "sc2_3b", "granite3b"):
                print(json.dumps(calibrate(session, m, "F1", K.RQ3_LAMBDA_GRID,
                                           [K.F1_LR])["chosen"]), flush=True)
        elif it == "fitcheck":
            # load a separate, disposable model instance in bf16: the step modifies weights
            session.release()
            from .modeling import load_model
            from .trainer import build_examples
            if Session.loader is not None:
                tok, model, _ = Session.loader(K.PRIMARY_MODEL)
            else:
                tok, model = load_model(K.PRIMARY_MODEL, dtype="bfloat16")
            with open(K.TRAIN_CORPUS, encoding="utf-8") as f:
                rows = json.load(f)[:4]
            ex, _ = build_examples(tok, rows, model.device)
            res = fitcheck(model, ex)
            S.write_json(os.path.join(S.mdir(K.PRIMARY_MODEL, ""), "fitcheck.json"), res)
            print(json.dumps(res), flush=True)
            del model


if __name__ == "__main__":
    main()
