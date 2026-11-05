"""CPU tests for actreg2.gap_extract_audit and actreg2.gap_extract_bounds (K-A audit).

The quirk is reproduced on a synthetic generation; the alternative extractor recovers the
class there and never changes a record the frozen rule already scores; the scoring code is the
frozen one (patched extractor restored afterwards); the upper-bound sandbox flips only empty
extractions and recomputes the summary. A data test re-checks the stored smoke re-score.
"""
import json
import os

import pytest

from actreg2 import codeutil as U
from actreg2 import gap_extract_audit as A
from actreg2 import gap_extract_bounds as B

FENCE = "`" * 3
CLS = ("class Box:\n    def __init__(self):\n        self.items = []\n\n"
       "    def put(self, x):\n        self.items.append(x)\n        return len(self.items)\n")
BUG = CLS + FENCE + " " + FENCE + "python\nclass Other:\n    def f(self):\n        return"
TEST = "b = Box()\nassert b.put(3) == 1\nassert b.put(4) == 2\n"


def test_frozen_rule_has_the_quirk():
    assert U.extract_code(BUG) == ""


def test_alt_extract_recovers_the_class():
    code = A.alt_extract(BUG)
    assert A.has_class(code) and "class Box" in code


def test_alt_extract_keeps_frozen_when_it_has_a_class():
    text = "Here:\n" + FENCE + "python\n" + CLS + FENCE + "\nDone."
    assert A.alt_extract(text) == U.extract_code(text)


def test_alt_extract_no_class_anywhere_returns_frozen():
    text = " ".join([FENCE] * 3)
    assert A.alt_extract(text) == U.extract_code(text)


def test_flag_categories():
    assert A.flag({"gen": "  "}) == "empty"
    assert A.flag({"gen": CLS, "scoreable": True}) == "ok"
    assert A.flag({"gen": "x = 1", "parses": True, "scoreable": False}) == "short"
    assert A.flag({"gen": "def f():\n    return 1\n" * 4, "parses": True,
                   "scoreable": False}) == "noclass"
    assert A.flag({"gen": "def f(:\n" * 10, "parses": False, "scoreable": False}) == "unparseable"


def test_extractor_patch_is_restored_and_used():
    from actreg2.scoring import score_generation
    frozen = U.extract_code
    m = U.lcom4_mean(CLS)
    with A.extractor(A.alt_extract):
        s = score_generation(BUG, CLS, U.lcom4(CLS), m, TEST)
    assert U.extract_code is frozen
    assert s["scoreable"] and s["test_pass"]
    s0 = score_generation(BUG, CLS, U.lcom4(CLS), m, TEST)
    assert not s0["parses"] and not s0["test_pass"]


def test_rescore_reports_change():
    rec = {"id": "t", "prompt": "neutral", "text": BUG, "gen": "", "prim_before": U.lcom4(CLS),
           "mean_before": U.lcom4_mean(CLS)}
    r = A.rescore(rec, {"source": CLS, "test": TEST})
    assert r["changed"] and r["stored_matches_frozen"] and r["flag_frozen"] == "empty"
    assert r["alt"]["test_pass"] and not r["frozen"]["test_pass"]


def _cell(recs):
    return {"meta": {"job": {"model": "m", "arm": "m__F1__task__nogate__lam0__lr0.001__s1",
                             "prompt": "neutral"}},
            "summary": {"n": len(recs), "pass": 0.0, "joint": 0.0}, "recs": recs}


def _rec(gen, ok=False):
    return {"id": "x", "gen": gen, "parses": ok, "scoreable": ok, "test_pass": ok,
            "raw_pass": ok, "joint": False, "mean_red": None}


def test_scan_counts(tmp_path):
    d = tmp_path / "runs" / "m" / "cells"
    d.mkdir(parents=True)
    (d / "c.json").write_text(json.dumps(_cell([_rec(""), _rec(CLS, True), _rec("")])),
                              encoding="utf-8")
    res = A.scan({"runs": str(tmp_path / "runs")})
    assert res["per_study"]["runs"]["empty"] == 2 and res["per_study"]["runs"]["n"] == 3
    assert res["groups"][0]["approach"] == "m__F1__task__nogate__lam0"
    assert res["cells_with_empty"][0]["empty"] == 2


def test_flip_upper_and_copy_tree(tmp_path):
    src = tmp_path / "src" / "m" / "cells"
    src.mkdir(parents=True)
    (src / "c.json").write_text(json.dumps(_cell([_rec(""), _rec(CLS, True), _rec("x" * 50)])),
                                encoding="utf-8")
    (tmp_path / "src" / "m" / "a.pt").write_bytes(b"0")
    info = B.copy_tree(str(tmp_path / "src"), str(tmp_path / "dst"), "upper")
    assert info["flipped"] == 1
    assert not (tmp_path / "dst" / "m" / "a.pt").exists()
    c = json.loads((tmp_path / "dst" / "m" / "cells" / "c.json").read_text(encoding="utf-8"))
    assert c["recs"][0]["test_pass"] and c["recs"][0]["joint"] and not c["recs"][2]["test_pass"]
    assert c["summary"]["pass"] == pytest.approx(2 / 3)
    assert c["summary"]["joint"] == pytest.approx(1 / 3)
    B.copy_tree(str(tmp_path / "src"), str(tmp_path / "dst2"), "frozen")
    assert (tmp_path / "dst2" / "m" / "cells" / "c.json").read_text(encoding="utf-8") == \
        (src / "c.json").read_text(encoding="utf-8")


def test_flatten_and_diff():
    a = B.flatten({"x": {"y": 1.0, "_p": 5}, "z": [1, 2]})
    assert a == {"x.y": 1.0, "z[0]": 1, "z[1]": 2}
    assert B.diff(a, {**a, "x.y": 1.5}) == [("x.y", 1.0, 1.5)]


SMOKE = os.path.join(A.OUT_DIR, "smoke_rescore.json")


@pytest.mark.skipif(not os.path.exists(SMOKE), reason="smoke re-score not run")
def test_stored_smoke_rescore():
    with open(SMOKE, encoding="utf-8") as fh:
        recs = json.load(fh)["records"]
    assert all(r["stored_matches_frozen"] for r in recs)
    changed = [r for r in recs if r["changed"]]
    assert changed and all(r["flag_frozen"] == "empty" for r in changed)


def test_regen_pick_splits_empty_and_controls():
    from actreg2 import gap_extract_regen as G
    recs = [_rec("", False) | {"id": "a"}, _rec(CLS, True) | {"id": "b"},
            _rec("", False) | {"id": "c"}, _rec(CLS, True) | {"id": "d"}]
    assert G.pick(recs, 1) == (["a", "c"], ["b"])


def test_report_paths_are_well_formed():
    from actreg2 import gap_extract_report as RP
    outs = set(RP.SRC)
    assert all(h[1] in outs for h in RP.headline_paths())
    assert all(c[1] in outs for c in RP.contrast_paths())
