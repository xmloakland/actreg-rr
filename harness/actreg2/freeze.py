"""Write harness/frozen/design.json from the pilot outputs. Commit it before Stage 1.

    python -m actreg2.freeze            # refuses if anything is missing or already frozen
    python -m actreg2.freeze --force    # overwrite (a deviation once Stage 1 is submitted)

The file fixes, before any confirmatory data exists: the number of runs per cell (from the
pilot report), the per-model taus for the selective and saturated gate rates, the F2
lambda and learning rate chosen on dev, the RQ3 per-model lambda, whether F2 trains with
gradient checkpointing, and whether the full-fine-tune arm fits. `actreg2.run` refuses
the confirmatory blocks without it and stamps its SHA into every cell.
"""
from __future__ import annotations

import argparse
import json
import os
import time

from . import config as K
from . import design as D
from . import store as S
from .run import git_commit

RQ3 = ("qwen7b", "sc2_3b", "granite3b")
ACCEPT_DECODE_MISMATCH = False
ACCEPT_LOSS_SCALE = False
ACCEPT_NO_REVISION = False


def collect() -> dict:
    missing, fz = [], {}

    def need(path, what):
        if not os.path.exists(path):
            missing.append("%s (%s)" % (what, path))
            return None
        obj = S.read_json(path)
        if obj.get("smoke"):
            missing.append("%s is a SMOKE artifact" % what)
        return obj

    rep = need(os.path.join(K.OUT, "pilot_report.json"), "pilot report")
    fz["n_confirm"] = rep["n_confirm"] if rep else None
    if rep and (rep.get("n_confirm") is None or rep["n_confirm"] > K.N_CAP):
        missing.append("a feasible n: the pilot report gives %s (infeasible: %s, cap %d). "
                       "Revisit the SESOIs or the design before Stage 1."
                       % (rep.get("n_confirm"), rep.get("infeasible"), K.N_CAP))
    fz["pilot_report"] = {k: rep[k] for k in ("n", "required_per_family", "binding",
                                              "n_floor")} if rep else None
    fz["taus"], fz["decoding"], fz["revisions"] = {}, {}, {}
    for m in (K.PRIMARY_MODEL,) + RQ3:
        t = need(os.path.join(K.OUT, m, "taus.json"), "taus for %s" % m)
        if t:
            fz["taus"][m] = {k: v["tau"] for k, v in t["taus"].items()}
            fz["decoding"][m] = t.get("decoding")
            fz["revisions"][m] = t.get("revision")
            for k in ("decoding", "revision"):
                if t.get(k) is None and not (k == "revision" and ACCEPT_NO_REVISION):
                    missing.append("%s for %s (taus.json predates the recording; delete it "
                                   "and rerun the pilot item that loads this model)" % (k, m))
    c = need(os.path.join(K.OUT, K.PRIMARY_MODEL, "calib_F2.json"), "F2 calibration")
    fz["F2"] = ({"lambda": c["chosen"]["lambda"], "lr": c["chosen"]["lr"],
                 "n_ties": len(c["ties"])} if c else None)
    fz["rq3"] = {}
    for m in RQ3:
        c = need(os.path.join(K.OUT, m, "calib_F1.json"), "RQ3 calibration for %s" % m)
        if c:
            fz["rq3"][m] = {"lambda": c["chosen"]["lambda"], "n_ties": len(c["ties"])}
    # gradient checkpointing for F2 if the feasibility runs came close to the card limit
    vr = [r["vram_gb"] for r in S.ledger_records()
          if r.get("kind") == "train" and "__F2__" in r.get("key", "") and r.get("vram_gb")]
    if fz["F2"] is not None:
        fz["F2"]["peak_vram_gb"] = max(vr) if vr else None
        fz["F2"]["grad_ckpt"] = bool(vr and max(vr) > 20.0)
    g = need(os.path.join(K.OUT, K.PRIMARY_MODEL, "f2grad.json"), "F2 fp16 gradient check")
    if fz["F2"] is not None and g:
        fz["F2"]["loss_scale"] = float(g["chosen_loss_scale"])
        fz["F2"]["loss_scale_adequate"] = bool(g["adequate"])
        if not g["adequate"] and not ACCEPT_LOSS_SCALE:
            missing.append("an adequate F2 loss scale (see runs/qwen3b/f2grad.json; rerun freeze "
                           "with --accept-loss-scale only with a stated reason)")
        if c and float(c.get("loss_scale", 1.0)) != float(g["chosen_loss_scale"]):
            missing.append("an F2 calibration made at the chosen loss scale (calibrated at %s, "
                           "chosen %s: rerun f2feas and f2calib after f2grad)"
                           % (c.get("loss_scale"), g["chosen_loss_scale"]))
    dc = need(os.path.join(K.OUT, K.PRIMARY_MODEL, "decode_check.json"), "decode check")
    fz["decode_check"] = ({p: {k: dc[p][k] for k in ("n", "identical_generations", "same_pass")}
                           for p in ("neutral", "directive")} if dc else None)
    if dc and not dc["ok"] and not ACCEPT_DECODE_MISMATCH:
        missing.append("a decode check that reproduces paper 1's archived generations "
                       "(see runs/qwen3b/decode_check.json; rerun freeze with "
                       "--accept-decode-mismatch only once the difference is understood "
                       "and described in the manuscript)")
    fc = need(os.path.join(K.OUT, K.PRIMARY_MODEL, "fitcheck.json"), "full-FT fit check")
    fz["full_ft"] = {"fits": fc.get("fits"), "peak_gb": fc.get("peak_gb"),
                     "optimizer": fc.get("optimizer")} if fc else None
    return fz, missing


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--accept-decode-mismatch", action="store_true")
    ap.add_argument("--accept-loss-scale", action="store_true")
    ap.add_argument("--accept-no-revision", action="store_true",
                    help="models loaded from a local path have no Hub commit hash")
    a = ap.parse_args(argv)
    global ACCEPT_DECODE_MISMATCH, ACCEPT_LOSS_SCALE, ACCEPT_NO_REVISION
    ACCEPT_DECODE_MISMATCH = a.accept_decode_mismatch
    ACCEPT_LOSS_SCALE = a.accept_loss_scale
    ACCEPT_NO_REVISION = a.accept_no_revision
    if os.path.exists(D.FROZEN) and not a.force:
        raise SystemExit("REFUSING: %s already exists (use --force; after Stage 1 that is a "
                         "deviation to report)" % D.FROZEN)
    fz, missing = collect()
    if missing:
        raise SystemExit("REFUSING TO FREEZE; missing:\n  " + "\n  ".join(missing))
    fz["frozen_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    fz["commit"] = git_commit()
    fz["seeds"] = {"confirm_first": K.SEEDS["confirm"][0], "n": fz["n_confirm"]}
    os.makedirs(os.path.dirname(D.FROZEN), exist_ok=True)
    S.write_json(D.FROZEN, fz)
    print(json.dumps(fz, indent=1))
    print("\nwrote %s -- commit it before submitting Stage 1." % D.FROZEN)


if __name__ == "__main__":
    main()
