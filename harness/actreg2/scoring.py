"""Per-generation scoring under paper 1's frozen validity rules (PREREG §1). Torch-free.

Empty, unparseable, or class-free generations are UNSCOREABLE: excluded from cohesion
aggregation and counted as test-fail. joint = test pass AND whole-design mean-LCOM4
strictly improves. Copied from `confirmatory/run_confirmatory.py::score_generation`.
"""
from __future__ import annotations

import difflib

from . import codeutil as U


def score_generation(text: str, source: str, prim_before: float, mean_before: float,
                     test_src: str | None, run_test: bool = True) -> dict:
    gen = U.extract_code(text)
    parses = bool(gen.strip()) and U.parses(gen)
    classes = U.lcom4_per_class(gen) if parses else []
    scoreable = bool(parses and len(classes) > 0)

    raw_pass, err = False, "unparseable"
    if parses and run_test and test_src is not None:
        bt = U.run_behavior_test(gen, test_src)
        raw_pass, err = bool(bt["pass"]), bt.get("error", "")
    test_pass = bool(raw_pass and scoreable)

    mean_after = float(sum(classes) / len(classes)) if scoreable else None
    prim_after = U.lcom4(gen) if scoreable else None
    mean_red = (mean_before - mean_after) if scoreable else None
    prim_red = (prim_before - prim_after) if scoreable else None
    return {
        "parses": parses, "scoreable": scoreable, "n_classes": len(classes),
        "test_pass": test_pass, "raw_pass": raw_pass, "test_err": err,
        "prim_red": prim_red, "mean_red": mean_red,
        "joint": bool(test_pass and mean_red is not None and mean_red > 0),
        "diff_sim": difflib.SequenceMatcher(None, source, gen).ratio() if parses else None,
        "gen": gen,
    }


def score_dev(text: str, row: dict) -> dict:
    """Dev-split criterion (paper 1): trace-equal public API AND mean-LCOM4 improves."""
    s = score_generation(text, row["before_code"], row["prim_before"], row["mean_before"],
                         None, run_test=False)
    ok = s["scoreable"] and U.dev_behavior_equal(row["before_code"], s["gen"], row["entry"])
    red = s["mean_red"] if s["scoreable"] else None
    return {"joint": bool(ok and red is not None and red > 0), "mean_red": red}
