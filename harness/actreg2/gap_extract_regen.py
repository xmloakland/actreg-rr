"""K-A, part 3 (indicative): regenerate the base Qwen-3B directive outputs whose stored
extraction is empty, ON THE CPU, and re-score them with both extractors.

    CUDA_VISIBLE_DEVICES=-1 python -X utf8 -m actreg2.gap_extract_regen      (from harness/)

The base model's directive cell (runs/qwen3b/cells/bench__base__directive.json; the same four
tasks are empty in every tree's copy of that cell) enters H3, the replication's prompt-only
comparator and effectiveness.md, so these four records carry the largest single shifts of the
upper bound. The stored records were generated on the GPU in float16, in batches of 12; here
the model runs in float32 on the CPU in one batch, so greedy decoding need not reproduce them.
Control tasks (stored extraction non-empty) are regenerated alongside: only if their frozen
extraction equals the stored one is the regeneration taken as a reproduction. Never touches a
GPU (refuses if CUDA is visible) or a run tree (read-only); writes runs_gap/extract_audit/
regen_base_qwen3b.json and a log line per unit.
"""
from __future__ import annotations

import json
import os
import platform
import sys
import time

from . import config as K
from . import gap_extract_audit as A

CELL = os.path.join(K.REPO, "runs", "qwen3b", "cells", "bench__base__directive.json")
N_CONTROL = 4
OUT = os.path.join(A.OUT_DIR, "regen_base_qwen3b.json")
LOG = os.path.join(A.OUT_DIR, "regen_base_qwen3b.log")


def pick(recs: list, n_control: int = N_CONTROL) -> tuple[list, list]:
    """(ids with an empty stored extraction, the first n_control ids with a non-empty one)."""
    empty = [r["id"] for r in recs if A.flag(r) == "empty"]
    ctrl = [r["id"] for r in recs if A.flag(r) != "empty"][:n_control]
    return empty, ctrl


def main(argv: list | None = None) -> int:
    import torch
    if torch.cuda.is_available():
        raise SystemExit("REFUSING: CUDA is visible; run with CUDA_VISIBLE_DEVICES=-1 (CPU only)")
    from . import bench
    from .modeling import generate_batch, load_model
    from .scoring import score_generation
    os.makedirs(A.OUT_DIR, exist_ok=True)
    log = open(LOG, "a", encoding="utf-8")

    def say(m: str) -> None:
        line = "[%s] %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), m)
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()
    with open(CELL, encoding="utf-8") as fh:
        cell = json.load(fh)
    meta, recs = cell["meta"], {r["id"]: r for r in cell["recs"]}
    say("START %s; python %s; torch %s; %s; cell %s (commit %s, revision %s)" % (
        " ".join(sys.argv), platform.python_version(), torch.__version__, platform.processor(),
        os.path.relpath(CELL, K.REPO), meta.get("commit"), meta.get("revision")))
    empty, ctrl = pick(cell["recs"])
    tasks = {t["name"]: t for t in bench.load_tasks()}
    tmpl = bench.load_prompts()["directive"]
    tok, model = load_model("qwen3b", dtype="float32", revision=meta.get("revision"))
    ids = empty + ctrl
    t0 = time.time()
    texts = generate_batch(tok, model, [tmpl.format(code=tasks[i]["source"]) for i in ids], K.GEN_EXEC)
    say("generated %d outputs in %.0f s" % (len(ids), time.time() - t0))
    rows = []
    for i, text in zip(ids, texts):
        t = tasks[i]
        args = (text, t["source"], A.U.lcom4(t["source"]), A.U.lcom4_mean(t["source"]), t["test"])
        fz = score_generation(*args)
        with A.extractor(A.alt_extract):
            alt = score_generation(*args)
        row = {"id": i, "role": "empty" if i in empty else "control",
               "stored_gen_empty": not (recs[i].get("gen") or "").strip(),
               "regen_frozen_equals_stored": fz["gen"] == recs[i].get("gen"),
               "stored": {k: recs[i][k] for k in ("test_pass", "joint")},
               "frozen": {k: fz[k] for k in ("parses", "scoreable", "test_pass", "joint", "mean_red")},
               "alt": {k: alt[k] for k in ("parses", "scoreable", "test_pass", "joint", "mean_red")},
               "text_tail": text[-300:], "text_chars": len(text)}
        rows.append(row)
        say("unit %s role=%s reproduces=%s frozen_pass=%s alt_pass=%s alt_joint=%s" % (
            i, row["role"], row["regen_frozen_equals_stored"], fz["test_pass"], alt["test_pass"], alt["joint"]))
    A.write_json(OUT, {"cell": os.path.relpath(CELL, K.REPO), "device": "cpu", "dtype": "float32",
                       "batch": len(ids), "note": __doc__.split("\n\n")[1], "rows": rows})
    say("END exit 0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
