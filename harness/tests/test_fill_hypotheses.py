"""Tests for the hypothesis-table formatter (harness/analysis/fill_hypotheses.py)."""
import importlib.util
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
SCRIPT = HERE.parent / "analysis" / "fill_hypotheses.py"


def _load():
    spec = importlib.util.spec_from_file_location("fill_hypotheses", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_fmt_p_small_and_large():
    m = _load()
    assert m.fmt_p(7.81e-14) == "$7.8{\\times}10^{-14}$"
    assert m.fmt_p(0.535) == "0.535"
    assert m.fmt_p(0.0009) == "$9.0{\\times}10^{-4}$"


def test_fmt_level_strips_zeros():
    m = _load()
    assert m.fmt_level(0.05) == "0.05"
    assert m.fmt_level(0.0125) == "0.0125"
    assert m.fmt_level(0.1) == "0.1"


def test_status_rules():
    m = _load()
    assert m.status("H1", {"status": "not applicable: no collapse"}) == "not applicable (no collapse in LoRA)"
    assert m.status("H5", {"status": "not supported", "difference": "demonstrated"}) == "not supported; difference demonstrated"
    assert m.status("H3", {"status": "supported"}) == "supported"


def test_main_renders_five_rows(tmp_path, monkeypatch):
    m = _load()
    hyp = {}
    for h, n in (("H1", 60), ("H2", 120), ("H3", 60), ("H4", 60), ("H5", 60)):
        hyp[h] = {"n": n, "mean": 0.1, "ci95": [0.0, 0.2], "p": 0.02, "holm_threshold": 0.05, "status": "supported"}
    src = tmp_path / "RESULTS.json"
    src.write_text(json.dumps({"hypotheses": hyp}), encoding="utf-8")
    dst = tmp_path / "hypotheses.tex"
    monkeypatch.setattr(m, "SRC", str(src))
    monkeypatch.setattr(m, "DST", str(dst))
    assert m.main() == 0
    body = dst.read_bytes().decode("ascii")
    lines = body.split("\r\n")
    assert lines[:5] == [line for line in lines[:5] if line.startswith(("H1", "H2", "H3", "H4", "H5"))]
    assert lines[5] == "\\bottomrule"
    assert "$+0.10$ [$+0.00$, $+0.20$]" in lines[0]
