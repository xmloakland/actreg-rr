"""G1 second sensitivity (CPU), pre-registered in runs_gap/classeval/DESIGN.md ("Extraction (K-A)").

    python -X utf8 -m actreg2.gap_classeval_altx

The K-A audit's corrected extractor (`gap_extract_audit.alt_extract`) is applied to the stored
held-out texts: it differs from the frozen `codeutil.extract_code` only on records the frozen rule
leaves without a class, so only those records are re-scored (with `scoring.score_generation`,
unchanged), and the whole report is recomputed (heldout/report_altx.json/md). Labelled
sensitivity; it never changes a verdict.
"""
from __future__ import annotations

import json
import os
import sys

from . import gap_classeval_report as REP
from . import gap_extract_audit as A
from .gap_classeval_plan import OUT_ROOT, check_write, load_tasks
from .scoring import score_generation


def rescore_records(records: dict) -> tuple[dict, dict]:
    """Records with the corrected extractor applied; and per-cell counts of changed records."""
    tasks = {t["id"]: t for t in load_tasks("heldout")}
    out, changed = {}, {}
    with A.extractor(A.alt_extract):
        for key, r in records.items():
            recs, n_rescored, n_gain = [], 0, 0
            for x in r["recs"]:
                y = dict(x)
                if not A.has_class(A.FROZEN_EXTRACT(x["text"])):
                    t = tasks[x["id"]]
                    y.update(score_generation(x["text"], t["source"], t["prim_before"],
                                              t["mean_before"], t["test"]))
                    y["code_truncated"] = bool(y.get("hit_max_new") and not y["parses"])
                    n_rescored += 1
                    n_gain += int(bool(y["test_pass"])) - int(x["test_pass"] in (True, "True"))
                recs.append(y)
            out[key] = {"meta": {**r["meta"], "extractor": "alt_extract"}, "recs": recs}
            changed[key] = {"rescored": n_rescored, "pass_change": n_gain}
    return out, changed


def main(argv: list | None = None) -> int:
    records, changed = rescore_records(REP.load_records("heldout"))
    res = REP.analyse_records(records, "heldout")
    res["sensitivity"] = "corrected extractor (gap_extract_audit.alt_extract) on the stored texts"
    res["rescored"] = changed
    out = check_write(os.path.join(OUT_ROOT, "heldout"))
    with open(os.path.join(out, "report_altx.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, default=float)
    with open(os.path.join(out, "report_altx.md"), "w", encoding="utf-8") as f:
        f.write("Sensitivity: %s.\n\n" % res["sensitivity"] + REP.markdown(res))
    print(REP.markdown(res))
    print({k: v for k, v in changed.items() if v["rescored"]})
    return 0


if __name__ == "__main__":
    sys.exit(main())
