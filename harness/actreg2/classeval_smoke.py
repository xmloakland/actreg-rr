"""SMOKE test of the ClassEval-derived bench: the BASE model only, on the SMOKE split only.

    python -X utf8 -m actreg2.classeval_smoke [--model qwen3b]     (from harness/)

Generates greedily (the harness's pinned decoding) under both frozen prompts (neutral and
directive from exec_bench_v3) and scores every generation with `scoring.score_generation`
(test pass, LCOM4, joint-win), exactly as the main bench is scored. Also re-runs each
ORIGINAL class against its suite as a sanity check of the tests. No adapter is ever loaded
here, and the HELD-OUT split is refused: it is reserved for a later frozen design.
Writes new files under bench_classeval/smoke/ (never overwrites).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time

from . import classeval_build as CB
from . import codeutil as U

SMOKE_DIR = os.path.join(CB.OUT_DIR, "smoke")


def _log(fh, msg: str):
    line = "[%s] %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg)
    print(line, flush=True)
    fh.write(line + "\n")
    fh.flush()


def smoke_tasks() -> list:
    """The SMOKE split, hash-checked; refuses if any held-out id slipped in."""
    tasks, man = CB.load_split("smoke")
    held = {r["id"] for r in man["tasks"] if r["split"] == "heldout"}
    if not tasks or any(t["id"] in held for t in tasks):
        raise SystemExit("REFUSING: smoke split is empty or contains a held-out task")
    return [{**t, "prim_before": U.lcom4(t["source"]), "mean_before": U.lcom4_mean(t["source"])}
            for t in tasks]


def original_check(tasks: list) -> list:
    """Each original class against its own suite (must all pass: the build's oracle)."""
    return [{"id": t["id"], "pass": bool(U.run_behavior_test(t["source"], t["test"],
                                                             timeout=CB.TEST_TIMEOUT)["pass"])}
            for t in tasks]


def generate_and_score(tok, model, tasks: list, template: str, prompt: str, bs: int,
                       fh) -> list:
    from .modeling import generate_batch
    from .scoring import score_generation
    recs = []
    for i in range(0, len(tasks), bs):
        chunk = tasks[i:i + bs]
        texts = generate_batch(tok, model, [template.format(code=t["source"]) for t in chunk],
                               CB.GEN_CLASSEVAL, max_len=1024)
        for t, text in zip(chunk, texts):
            s = score_generation(text, t["source"], t["prim_before"], t["mean_before"],
                                 t["test"])
            n_out = len(tok(text)["input_ids"])
            rec = {"id": t["id"], "kind": t["kind"], "prompt": prompt, **s,
                   "out_tokens": n_out, "hit_max_new": n_out >= CB.GEN_CLASSEVAL - 1,
                   "prim_before": t["prim_before"], "mean_before": t["mean_before"],
                   "text": text}
            recs.append(rec)
            _log(fh, "unit %s/%s pass=%d joint=%d parses=%d mean_red=%s out_tok=%d" % (
                prompt, t["id"], s["test_pass"], s["joint"], s["parses"],
                None if s["mean_red"] is None else round(s["mean_red"], 3), n_out))
    return recs


def summary(recs: list) -> dict:
    out = {}
    for prompt in sorted({r["prompt"] for r in recs}):
        for kind in ("all", "natural", "merged"):
            rs = [r for r in recs if r["prompt"] == prompt and (kind == "all" or r["kind"] == kind)]
            if not rs:
                continue
            reds = [r["mean_red"] for r in rs if r["mean_red"] is not None]
            out["%s/%s" % (prompt, kind)] = {
                "n": len(rs), "pass": sum(r["test_pass"] for r in rs) / len(rs),
                "joint": sum(r["joint"] for r in rs) / len(rs),
                "parses": sum(r["parses"] for r in rs) / len(rs),
                "hit_max_new": sum(r["hit_max_new"] for r in rs),
                "mean_red": sum(reds) / len(reds) if reds else None}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="qwen3b")
    ap.add_argument("--bs", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(SMOKE_DIR, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    fh = open(os.path.join(SMOKE_DIR, "smoke_%s_%s.log" % (args.model, stamp)), "w",
              encoding="utf-8")
    code = 1
    try:
        import torch
        import transformers
        _log(fh, "command: %s" % " ".join([sys.executable] + sys.argv))
        _log(fh, "commit: %s (working tree may hold uncommitted classeval_* files)"
             % CB.git_head())
        _log(fh, "env: python %s torch %s transformers %s cuda %s gpu %s host %s" % (
            platform.python_version(), torch.__version__, transformers.__version__,
            torch.cuda.is_available(),
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-",
            platform.node()))
        from . import bench
        from .modeling import decoding_snapshot, load_model, model_revision
        tasks = smoke_tasks()
        _log(fh, "smoke tasks: %s" % [t["id"] for t in tasks])
        orig = original_check(tasks)
        _log(fh, "unit original-classes pass %d/%d" % (sum(o["pass"] for o in orig), len(orig)))
        tok, model = load_model(args.model)
        prompts = bench.load_prompts()
        recs = []
        for name in ("neutral", "directive"):
            recs += generate_and_score(tok, model, tasks, prompts[name], name, args.bs, fh)
        summ = summary(recs)
        result = {"model": args.model, "revision": model_revision(model),
                  "decoding": decoding_snapshot(model), "max_new": CB.GEN_CLASSEVAL,
                  "split": "smoke", "label": "SMOKE: base model, smoke split, not a finding",
                  "original_check": orig, "summary": summ, "records": recs}
        path = os.path.join(SMOKE_DIR, "smoke_%s_%s.json" % (args.model, stamp))
        with open(path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=1)
        _log(fh, "summary: %s" % json.dumps(summ))
        _log(fh, "wrote %s" % path)
        code = 0
    finally:
        _log(fh, "END exit_code=%d" % code)
        fh.close()
    sys.exit(code)


if __name__ == "__main__":
    main()
