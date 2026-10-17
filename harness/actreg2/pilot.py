"""Pilot (plan §8): allowed before Stage 1, reported as a pilot, never part of the sample.

    python -m actreg2.pilot --item sd         # F1, 6 pilot seeds, all gate cells, bench v3
    python -m actreg2.pilot --item f2feas     # F2 on the dev split, 3 seeds (after f2grad)
    python -m actreg2.pilot --item f2calib    # F2 lambda x lr grid on dev (paper 1's rule)
    python -m actreg2.pilot --item rq3calib   # per-model lambda on dev at the selective rate
    python -m actreg2.pilot --item fitcheck   # one full-fine-tune step: does it fit 24 GB?
    python -m actreg2.pilot --item f2grad     # F2 L_align gradients, fp16 vs fp32 -> loss scale
    python -m actreg2.pilot --item decode     # base cells vs paper 1's archived generations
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
    from .run import pilot_f2_loss_scale
    rows = []
    for lam in lams:
        for lr in lrs:
            t = D.Train(model, family, "probe", "sel", float(lam), float(lr), K.SEEDS["calib"][0])
            e = D.Eval(model, t.key, "neutral", "dev")
            execute([t, e], session)
            if not os.path.exists(S.cell_path(e)):
                # non-finite training: this grid point is invalid, never selected
                rows.append({"lambda": float(lam), "lr": float(lr), "joint": -1.0,
                             "mean_red": -1e9, "nonfinite": True})
                print("[calib] %s %s lam=%g lr=%g -> NON-FINITE, excluded from selection"
                      % (model, family, lam, lr), flush=True)
                continue
            summ = S.read_json(S.cell_path(e))["summary"]
            rows.append({"lambda": float(lam), "lr": float(lr), **summ})
            print("[calib] %s %s lam=%g lr=%g -> dev joint %.3f mean_red %+.3f"
                  % (model, family, lam, lr, summ["joint"], summ["mean_red"]), flush=True)
    sel = _select(rows)
    out = {"model": model, "family": family, "rule": "argmax(dev joint, dev mean_red); ties by "
           "grid order (lambda outer, lr inner)", "smoke": SMOKE,
           "loss_scale": pilot_f2_loss_scale() if family == "F2" else 1.0, **sel}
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
    import time as _t
    try:
        t0 = _t.time()
        for i in range(steps):
            ids, labels = examples[i % len(examples)]
            opt.zero_grad()
            model(input_ids=ids, labels=labels).loss.backward()
            opt.step()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        res["sec_per_step"] = round((_t.time() - t0) / steps, 2)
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


# --------------------------------------------------------------------------- f2grad
def _align_grads(model, probe, examples, state=None, loss_scale=1.0):
    """Gradient of L_align alone (probe objective, gate 1) w.r.t. the F2 LoRA factors, at a
    fixed adapter state (A from the F2 init, B small and nonzero, so A and B both receive
    gradient). Returns (flat grad, state); pass the state back to compare like with like."""
    import torch
    import torch.nn.functional as F
    from .families import Intervention
    torch.manual_seed(0)
    iv = Intervention(model, "F2", probe.layer)
    if state is not None:
        iv.load(state)
    else:
        # move off B = 0 so that A receives gradient too (a slightly trained adapter)
        g = torch.Generator().manual_seed(7)
        with torch.no_grad():
            for m in iv.lora.values():
                m.B.copy_(1e-3 * torch.randn(m.B.shape, generator=g).to(m.B.device))
    params = iv.parameters()
    for p in params:
        p.requires_grad_(True)
        p.grad = None
    try:
        with iv.active():
            for ids, labels in examples:
                model(input_ids=ids)
                ht = iv.stash["h"][0][labels[0] != -100]
                la = F.softplus(-(probe.z(ht) @ probe.w + probe.b)).mean() / len(examples)
                (la * loss_scale).backward()
        g = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).detach()
                       .float().flatten().cpu() for p in params]) / loss_scale
    finally:
        for p in params:
            p.requires_grad_(False)
    return g, iv.state()


def _agree(g, ref):
    # float64 throughout: the L_align gradients are tiny, and F.cosine_similarity in fp32
    # returned 1.0013 for a vector against itself, a larger error than the rule's 0.001 margin
    nz = ref != 0
    g, ref = g.double(), ref.double()
    gn, rn = float(g.norm()), float(ref.norm())
    cos = float(g @ ref) / (gn * rn) if gn > 0 and rn > 0 else float("nan")
    ratio = gn / rn if rn > 0 else float("nan")
    return {"cosine": cos, "norm_ratio": ratio,
            "zero_frac_where_ref_nonzero": float(((g == 0) & nz).sum() / max(int(nz.sum()), 1))}


def grad_agreement(lo_grads: dict, ref32=None):
    """{scale: fp16 grad} -> the chosen scale.

    Decision (fixed before the pilot): the smallest scale whose gradient agrees with the
    fp16 gradient at the LARGEST scale (cosine >= GRAD_COS_MIN, norm ratio in
    GRAD_RATIO_BAND). Comparing fp16 with fp16 isolates underflow, which is what a loss
    scale can fix, from forward-precision differences, which it cannot. Agreement with the
    fp32 reference is reported descriptively for every scale."""
    import torch
    top = lo_grads[max(lo_grads)]
    rows, chosen = [], None
    for s in sorted(lo_grads):
        g = lo_grads[s]
        r = {"loss_scale": s, **_agree(g, top), "finite": bool(torch.isfinite(g).all())}
        if ref32 is not None:
            r["vs_fp32"] = _agree(g, ref32)
        r["ok"] = bool(r["finite"] and r["cosine"] >= K.GRAD_COS_MIN
                       and K.GRAD_RATIO_BAND[0] <= r["norm_ratio"] <= K.GRAD_RATIO_BAND[1])
        rows.append(r)
        if r["ok"] and chosen is None:
            chosen = s
    top_ok = True
    if ref32 is not None:
        top_ok = _agree(top, ref32)["cosine"] >= K.GRAD_TOP_VS_FP32_COS_MIN
    return {"rows": rows, "chosen_loss_scale": chosen if chosen is not None else max(lo_grads),
            "adequate": bool(chosen is not None and top_ok), "top_scale_vs_fp32_ok": top_ok,
            "rule": "smallest scale in %s whose fp16 gradient has cosine >= %.3f and norm ratio "
                    "in %s against the fp16 gradient at the largest scale; adequate only if the "
                    "largest scale itself reaches cosine >= %.2f against fp32"
                    % (K.LOSS_SCALES, K.GRAD_COS_MIN, K.GRAD_RATIO_BAND,
                       K.GRAD_TOP_VS_FP32_COS_MIN)}


def f2grad(session_loader=None, n_examples: int = 4) -> dict:
    """Load the model in fp16 (the training dtype), take L_align gradients at each loss
    scale, release it, reload in fp32 with gradient checkpointing, and compare."""
    import torch
    from .modeling import Probe, load_model
    from .trainer import build_examples
    with open(K.TRAIN_CORPUS, encoding="utf-8") as f:
        rows = json.load(f)[:n_examples]
    lo, st = {}, None
    if session_loader is not None:
        tok, model, probe = session_loader(K.PRIMARY_MODEL)
    else:
        tok, model = load_model(K.PRIMARY_MODEL)
        probe = Probe(K.PRIMARY_MODEL)
    probe.to(model.device)
    ex, _ = build_examples(tok, rows, model.device)
    for s in K.LOSS_SCALES:
        lo[s], st = _align_grads(model, probe, ex, st, s)
    # overflow check: a few full-objective steps at the worst grid point, at the scale the
    # rule will choose (computed now from fp16 alone)
    from .trainer import NonFiniteError, train_one
    pre = grad_agreement(lo)
    ones = np.ones(len(ex))
    try:
        train_one(model, ex, ones, probe, family="F2", objective="probe",
                  lam=max(K.F2_LAMBDA_GRID), seed=0, steps=5, lr=max(K.F2_LR_GRID),
                  loss_scale=pre["chosen_loss_scale"])
        full_finite = True
    except NonFiniteError:
        full_finite = False
    if session_loader is None:
        del model
        torch.cuda.empty_cache()
        tok, model = load_model(K.PRIMARY_MODEL, dtype="float32")
        probe.to(model.device)
        ex, _ = build_examples(tok, rows, model.device)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.train()
    ref, _ = _align_grads(model, probe, ex, st, 1.0)
    out = grad_agreement(lo, ref)
    out["full_objective_finite_at_chosen_scale"] = full_finite
    out["adequate"] = bool(out["adequate"] and full_finite)
    out["n_examples"] = len(ex)
    out["smoke"] = SMOKE
    return out


# --------------------------------------------------------------------------- decode
def decode_check(model: str = K.PRIMARY_MODEL) -> dict:
    """Compare the pilot's base cells (bench v3, frozen prompts) with the reference base-model
    cells in assets/decode_reference (the earlier study's archived generations, see
    assets/PROVENANCE.json), task by task, on the extracted code."""
    out = {"min_match": K.DECODE_MIN_MATCH}
    for prompt, fn in (("neutral", "qwen3b_base_neutral.json"),
                       ("directive", "qwen3b_base_directive.json")):
        ref = {r["id"]: r for r in json.load(open(os.path.join(K.ASSETS, "decode_reference", fn),
                                                  encoding="utf-8"))}
        cell = S.read_json(S.cell_path(D.Eval(model, "base", prompt)))
        mine = {r["id"]: r for r in cell["recs"]}
        common = sorted(set(ref) & set(mine))
        same_gen = [i for i in common if ref[i]["gen"] == mine[i]["gen"]]
        same_pass = [i for i in common if ref[i]["test_pass"] == mine[i]["test_pass"]]
        out[prompt] = {"n": len(common), "identical_generations": len(same_gen),
                       "same_pass": len(same_pass),
                       "paper1_pass": float(np.mean([ref[i]["test_pass"] for i in common])),
                       "pilot_pass": float(np.mean([mine[i]["test_pass"] for i in common])),
                       "differing_ids": sorted(set(common) - set(same_gen))[:20]}
    out["ok"] = all(out[p]["identical_generations"] >= K.DECODE_MIN_MATCH
                    for p in ("neutral", "directive"))
    out["smoke"] = SMOKE
    return out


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
    out = {"seeds": seeds, "n": len(seeds), "alpha": alpha, "contrasts": {},
           "sd_rule": "pilot SD pooled with the gate sweep's SD of the same contrast (same "
                      "model, family and gate rates; 10 runs), one-sided 80% upper bound on "
                      "the pooled df. Pre-specified before the pilot."}
    sw = P.load_sweep(os.path.join(K.REPO, "stage1", "data", "gate_sweep_runs.csv"))
    prior = {"anchor": P.sweep_runs(sw, "qwen3b", "actreg", "0.19")
             - P.sweep_runs(sw, "qwen3b", "task_only", "0.19"),
             "placebo_sel": P.sweep_runs(sw, "qwen3b", "actreg", "0.19")
             - P.sweep_runs(sw, "qwen3b", "sham", "0.19"),
             "did": P.did_runs(sw, "qwen3b")}
    for k, d in contrasts.items():
        sd = float(d.std(ddof=1)) if len(d) > 1 else float("nan")
        q = prior[k].dropna().to_numpy(float)
        dfp, dfq = len(d) - 1, len(q) - 1
        pooled = float(np.sqrt((dfp * sd ** 2 + dfq * q.std(ddof=1) ** 2) / (dfp + dfq)))
        out["contrasts"][k] = {"mean": float(d.mean()), "sd": sd,
                               "sd_upper80_pilot_only": P.sd_upper(sd, len(d)),
                               "sd_pooled": pooled, "df_pooled": dfp + dfq,
                               "sd_upper80": P.sd_upper(pooled, dfp + dfq + 1),
                               "values": d.tolist()}
    sd_anchor = out["contrasts"]["anchor"]["sd_upper80"]
    sd_did = out["contrasts"]["did"]["sd_upper80"]
    # Directive-prompt SD (H3, H5) is not re-estimated by the pilot: paper 1's value pooled
    # over its sources (df = 7 + 4 x 2 = 15), taken at the same one-sided 80% upper bound.
    pw = json.load(open(os.path.join(K.REPO, "stage1", "analysis", "results", "power.json")))
    sd_dir = P.sd_upper(pw["pooled_sd"]["family: task-only - prompt-only, directive joint"], 16)
    h2 = P.n_required(K.SESOI["H2"], sd_did, alpha=alpha, n_max=2 * K.N_CAP)
    req = {
        "H1": P.n_required(K.SESOI["H1"], sd_anchor, alpha=alpha, n_max=K.N_CAP),
        # H2 pools two families: runs per family = half the pooled requirement
        "H2": None if h2 is None else math.ceil(h2 / 2),
        "H3": P.n_required(K.SESOI["H3"], sd_dir, alpha=alpha),
        "H4": P.tost_n_required(math.sqrt(2) * sd_anchor, K.SESOI["H4"], alpha=alpha),
        "H5": P.tost_n_required(math.sqrt(2) * sd_dir, K.SESOI["H5"], alpha=alpha),
    }
    out["planning_sd"] = {"anchor_ub80": sd_anchor, "did_ub80": sd_did, "directive_ub80": sd_dir}
    out["required_per_family"] = req
    infeasible = [h for h, x in req.items() if x is None or x > K.N_CAP]
    out["n_floor"], out["n_cap"] = n_floor, K.N_CAP
    if infeasible:
        # never substitute a sentinel: the design must be revisited, not silently inflated
        out["n_confirm"] = None
        out["infeasible"] = infeasible
        out["binding"] = infeasible
    else:
        worst = max(req.values())
        out["n_confirm"] = int(max(n_floor, worst))
        out["binding"] = [h for h, x in req.items() if x == worst]
    out["smoke"] = SMOKE
    S.write_json(os.path.join(K.OUT, "pilot_report.json"), out)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--item", choices=["sd", "decode", "f2feas", "f2grad", "f2calib", "rq3calib",
                                       "fitcheck", "all"])
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if a.report:
        print(json.dumps(report(), indent=1))
        return
    # f2grad precedes f2feas/f2calib: they train F2 at the scale it chooses
    items = (["sd", "decode", "f2grad", "f2feas", "f2calib", "rq3calib", "fitcheck"]
             if a.item == "all" else [a.item])
    if a.dry_run:
        for it in items:
            if it in ("sd", "f2feas"):
                jobs = D.pilot_jobs(it)
                print(it, D.estimate([j for j in jobs if not S.done(j)]))
            elif it in ("decode", "f2grad"):
                print(it, "minutes")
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
        elif it == "decode":
            res = decode_check()
            S.write_json(os.path.join(S.mdir(K.PRIMARY_MODEL, ""), "decode_check.json"), res)
            print(json.dumps(res), flush=True)
            if not res["ok"]:
                print("[pilot] WARNING: decoding does not reproduce paper 1's archived "
                      "generations; freeze will refuse until this is understood", flush=True)
        elif it == "f2grad":
            session.release()
            res = f2grad(Session.loader)
            S.write_json(os.path.join(S.mdir(K.PRIMARY_MODEL, ""), "f2grad.json"), res)
            print(json.dumps(res), flush=True)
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
                rows = json.load(f)
            # the worst case for memory: the longest training examples
            rows = sorted(rows, key=lambda r: -len(r["before_code"] + r["after_code"]))[:2]
            ex, _ = build_examples(tok, rows, model.device)
            res = fitcheck(model, ex)
            S.write_json(os.path.join(S.mdir(K.PRIMARY_MODEL, ""), "fitcheck.json"), res)
            print(json.dumps(res), flush=True)
            del model


if __name__ == "__main__":
    main()
