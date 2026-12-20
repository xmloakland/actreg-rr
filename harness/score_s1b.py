"""S1b: score the stored selection-stage adapters of the settings the alternative rules
picked (rule_compare.json, confirm_oos.s1b_settings_to_score) on the 36 T tasks, both
prompts, so that those picks get a test outcome comparable to the confirmatory tree's.

    cd <root>/actreg_rr/harness
    python -X utf8 score_s1b.py --dry-run                # the cells it would produce, counts, GPU-hours
    python -X utf8 score_s1b.py [--models qwen3b ...] [--max-hours H]
    python -X utf8 score_s1b.py --settings proposed [--dry-run]   # S1c: the proposed picks' own
        selection-stage adapters (16 settings, 96 cells, meta.job.cell 's1c'), same tree, so that
        every rule's pick has an outcome on the same source

Inputs (read-only): the confirm tree (adapters <model>/adapters/<stem>__s<seed>.pt with their
sidecars, <model>/taus.json, ledger.jsonl for the timing estimate) and analysis/rule_compare.json.
Output: a NEW tree (default <root>/actreg_rr/runs_s1b, env ACTREG2_OUT; never an existing run tree):
<model>/cells/cfT__<stem>__s<seed>__<prompt>.json written by actreg2.confirm.ConfirmSession.eval_x
(the same generation path, decoding guards, T part and cell schema as the confirmatory test
stage, so the cells parse with rule_compare_oos.read_tree pointed at this tree), ledger.jsonl,
and score_s1b.log (opens with the command, commit and environment; one line per finished
cell; closes with an END line and the exit code). Resumable: a cell that exists under the
frozen design is skipped. Seeds are the selection-stage seeds (400-402): three runs per
setting, not the 20 test seeds of the confirmatory test stage; the comparison is with the
same adapters' V outcome, and is reported as such.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
DEFAULT_OUT = os.path.join(REPO, "runs_s1b")
DEFAULT_CONFIRM = r"<root>/actreg_rr_locus/runs_confirm"
RULE_JSON = os.path.join(HERE, "analysis", "rule_compare.json")
FORBIDDEN = ("runs", "runs_next", "runs_confirm", "runs_confirm2")
RE_STEM = re.compile(r"nx__(\w+?)__(F\d)@([\w.]+)__syn__(\w+)__(\w+)__lam([\d.]+)__lr([\d.]+)$")
PROMPTS = ("neutral", "directive")


# ----------------------------------------------------------------------------- planning
def spec_of_stem(stem: str):
    """The nextexp.Spec a stored selection-stage stem was trained with (asserted by key)."""
    from actreg2 import nextexp as N
    m = RE_STEM.match(stem)
    if not m:
        raise SystemExit("REFUSING: unparseable stem %s" % stem)
    model, fam, loc, obj, _gate, lam, lr = m.groups()
    lam, lr = float(lam), float(lr)
    if fam == "F2":
        spec = N.Spec("F2", obj, lam, lr)
    else:
        lays = tuple(int(x) for x in loc[1:].split("."))
        spec = N.Spec("F1", obj, lam, lr, edit_layer=lays[0]) if len(lays) == 1 \
            else N.Spec("F1", obj, lam, lr, edit_layers=lays)
    if N.XTrain(model, spec, 400).key != stem + "__s400":
        raise SystemExit("REFUSING: spec reconstruction does not reproduce %s" % stem)
    return model, spec


def seeds_of(setting: dict) -> list:
    return sorted(int(os.path.basename(p).rsplit("__s", 1)[1][:-3]) for p in setting["adapters"])


def load_settings(path: str = RULE_JSON, models: list | None = None, which: str = "alternatives") -> list:
    """'alternatives' (default): the settings the alternative rules picked and the confirmatory
    test stage did not score (confirm_oos.s1b_settings_to_score). 'proposed' (S1c): the settings
    the proposed rule picked per group (confirm_oos.models.<m>.groups.<a>.rules.R-proposed), so
    that every pick has an outcome on the selection-stage adapters (same-source comparison); their
    stems are asserted distinct from the alternatives' (no cell collision in the shared tree)."""
    with open(path, encoding="utf-8") as fh:
        oos = json.load(fh)["confirm_oos"]
    alt = [s for s in oos["s1b_settings_to_score"] if not models or s["model"] in models]
    if which == "alternatives":
        return sorted(alt, key=lambda s: (s["model"], s["stem"]))
    if which != "proposed":
        raise SystemExit("REFUSING: unknown --settings %s" % which)
    prop: dict = {}
    for m, mres in oos["models"].items():
        if models and m not in models:
            continue
        for a, g in mres["groups"].items():
            p = g["rules"]["R-proposed"]
            rec = prop.setdefault((m, p["stem"]), {"model": m, "stem": p["stem"], "lam": p["lam"], "lr": p["lr"],
                                                   "layers": p["layers"], "adapters": p["adapters"], "picked_by": []})
            rec["picked_by"].append("%s / R-proposed" % a)
    clash = {(s["model"], s["stem"]) for s in alt} & set(prop)
    if clash:
        raise SystemExit("REFUSING: proposed settings already in the S1b set: %s" % sorted(clash))
    return [prop[k] for k in sorted(prop)]


TAG = {"alternatives": "s1b", "proposed": "s1c"}      # meta.job.cell of the written cells


def plan(settings: list) -> list:
    """Every (model, stem, seed, prompt) cell: [{model, stem, seed, prompt, key, picked_by}]."""
    out = []
    for s in settings:
        for seed in seeds_of(s):
            for pr in PROMPTS:
                out.append({"model": s["model"], "stem": s["stem"], "seed": seed, "prompt": pr,
                            "arm": "%s__s%d" % (s["stem"], seed),
                            "key": "cfT__%s__s%d__%s" % (s["stem"], seed, pr),
                            "family": s["stem"].split("__")[2][:2], "picked_by": s["picked_by"]})
    return out


def timing(confirm: str) -> dict:
    """(model, family) -> mean seconds of a cfT evaluation in the confirm ledger."""
    acc: dict = {}
    path = os.path.join(confirm, "ledger.jsonl")
    if not os.path.exists(path):
        return {}
    for line in open(path, encoding="utf-8"):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("kind") == "nx_eval" and r.get("key", "").startswith("cfT__"):
            parts = r["key"].split("__")
            acc.setdefault((parts[2], parts[3][:2]), []).append(float(r["sec"]))
    return {k: sum(v) / len(v) for k, v in acc.items()}


def estimate(cells: list, sec: dict) -> dict:
    per_model: dict = {}
    for c in cells:
        s = sec.get((c["model"], c["family"]))
        rec = per_model.setdefault(c["model"], {"n_cells": 0, "sec": 0.0, "n_unknown": 0})
        rec["n_cells"] += 1
        if s is None:
            rec["n_unknown"] += 1
        else:
            rec["sec"] += s
    for rec in per_model.values():
        rec["gpu_hours"] = round(rec["sec"] / 3600.0, 2)
        del rec["sec"]
    return {"per_model": per_model, "n_cells": len(cells),
            "gpu_hours": round(sum(v["gpu_hours"] for v in per_model.values()), 2),
            "basis": "mean seconds per cfT cell by (model, family) in the confirm ledger"}


def check_out(out: str, confirm: str) -> str:
    out = os.path.abspath(out)
    if os.path.basename(os.path.normpath(out)).lower() in FORBIDDEN or \
            os.path.normcase(out) == os.path.normcase(os.path.abspath(confirm)):
        raise SystemExit("REFUSING: %s is a stored run tree; S1b writes to a new tree" % out)
    return out


# ----------------------------------------------------------------------------- logging
class Log:
    def __init__(self, path: str):
        self.path = path

    def line(self, text: str) -> None:
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write("%s %s\n" % (time.strftime("%Y-%m-%dT%H:%M:%S"), text))
        print(text, flush=True)


def environment() -> dict:
    env = {"python": sys.version.split()[0], "platform": platform.platform()}
    try:
        import torch
        env["torch"] = torch.__version__
        env["cuda"] = torch.version.cuda
        env["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception as e:                                      # noqa: BLE001
        env["torch"] = "unavailable: %r" % (e,)
    return env


def commit() -> str:
    try:
        return subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True,
                              text=True, timeout=10).stdout.strip()
    except Exception:                                           # noqa: BLE001
        return "unknown"


# ----------------------------------------------------------------------------- running
def bind_adapters(confirm: str) -> None:
    """eval_x resolves adapters through nextexp.adapter_path / sidecar (K.OUT); point them at
    the stored confirm tree, read-only. Cells still go to K.OUT."""
    from actreg2 import nextexp as N
    N.adapter_path = lambda t: os.path.join(confirm, t.model, "adapters", t.key + ".pt")
    N.sidecar = lambda t: os.path.join(confirm, t.model, "adapters", t.key + ".json")


def copy_taus(confirm: str, out: str, model: str) -> None:
    src, dst = os.path.join(confirm, model, "taus.json"), os.path.join(out, model, "taus.json")
    if os.path.exists(src) and not os.path.exists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(src, dst)


def run(cells: list, confirm: str, out: str, max_hours: float | None, log: Log, tag: str = "s1b") -> int:
    from actreg2 import confirm as C
    from actreg2 import design as D
    from actreg2 import nextexp as N
    frozen = D.load_frozen(required=True)
    bind_adapters(confirm)
    session, budget = C.ConfirmSession(frozen), C.Budget(max_hours)
    n_done = n_skip = 0
    for c in cells:
        model, spec = spec_of_stem(c["stem"])
        job = C.CEval(model, c["arm"], c["prompt"], "T", spec, tag)
        if N.done(job, frozen):
            n_skip += 1
            continue
        if not budget.allows(job):
            log.line("budget reached; stopping cleanly before %s" % job.key)
            return 3
        copy_taus(confirm, out, model)
        t0 = time.time()
        summary = session.eval_x(job)
        n_done += 1
        log.line("cell %s sec %.1f pass %.3f joint %.3f (%d done, %d skipped)" % (
            job.key, time.time() - t0, summary["pass"], summary["joint"], n_done, n_skip))
    log.line("all cells present: %d scored now, %d already stored" % (n_done, n_skip))
    return 0


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--max-hours", type=float)
    ap.add_argument("--out", default=os.environ.get("ACTREG2_OUT") or DEFAULT_OUT)
    ap.add_argument("--confirm", default=os.environ.get("ACTREG_RR_CONFIRM") or DEFAULT_CONFIRM)
    ap.add_argument("--rule-json", default=RULE_JSON)
    ap.add_argument("--settings", choices=sorted(TAG), default="alternatives",
                    help="alternatives (default, S1b) or proposed (S1c: the proposed picks' selection-stage adapters)")
    a = ap.parse_args(argv)
    out = check_out(a.out, a.confirm)
    os.environ["ACTREG2_OUT"] = out
    sys.path.insert(0, HERE)
    cells = plan(load_settings(a.rule_json, a.models, a.settings))
    est = estimate(cells, timing(a.confirm))
    if a.dry_run:
        for c in cells:
            exists = os.path.exists(os.path.join(out, c["model"], "cells", c["key"] + ".json"))
            print("%s %s  [%s]%s" % (c["model"], c["key"], "; ".join(c["picked_by"]), "  (stored)" if exists else ""))
        print(json.dumps({"settings": a.settings, "cell_tag": TAG[a.settings], "out": out, "confirm": a.confirm,
                          "n_settings": len({(c["model"], c["stem"]) for c in cells}), **est}, indent=1))
        return 0
    os.makedirs(out, exist_ok=True)
    log = Log(os.path.join(out, "score_s1b.log"))
    log.line("START command: %s" % " ".join(sys.argv))
    log.line("commit %s; environment %s" % (commit(), json.dumps(environment())))
    log.line("confirm tree %s; out %s; settings %s (cell tag %s); %d cells; estimate %s" % (
        a.confirm, out, a.settings, TAG[a.settings], len(cells), json.dumps(est)))
    code = 1
    try:
        code = run(cells, a.confirm, out, a.max_hours, log, TAG[a.settings])
    finally:
        log.line("END exit=%d" % code)
    return code


if __name__ == "__main__":
    sys.exit(main())
