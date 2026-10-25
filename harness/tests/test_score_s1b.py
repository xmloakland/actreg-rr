"""CPU tests for harness/score_s1b.py: stem -> Spec reconstruction, the cell plan, the
timing estimate, the output-tree guard and a dry run on the real rule_compare.json (no GPU,
nothing written)."""
import json
import os
import sys

import pytest

HARNESS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HARNESS)

import score_s1b as S1  # noqa: E402

STEMS = ["nx__granite3b__F1@L15__syn__probe__sel__lam1__lr0.001",
         "nx__granite3b__F1@L5.10.15__syn__task__nogate__lam0__lr0.0001",
         "nx__sc2_3b__F2@all__syn__probe__sel__lam10__lr0.0001"]


def _setting(stem, seeds=(400, 401, 402)):
    model = stem.split("__")[1]
    return {"model": model, "stem": stem, "lam": 0.0, "lr": 1e-3, "layers": "x", "picked_by": ["edit plain / R-x"],
            "adapters": ["D:/x/%s/adapters/%s__s%d.pt" % (model, stem, s) for s in seeds]}


def test_spec_of_stem_reproduces_the_training_key():
    from actreg2 import nextexp as N
    for stem in STEMS:
        model, spec = S1.spec_of_stem(stem)
        assert N.XTrain(model, spec, 401).key == stem + "__s401"
    assert S1.spec_of_stem(STEMS[1])[1].edit_layers == (5, 10, 15)
    assert S1.spec_of_stem(STEMS[0])[1].edit_layer == 15 and S1.spec_of_stem(STEMS[2])[1].family == "F2"
    with pytest.raises(SystemExit):
        S1.spec_of_stem("nx__granite3b__F9@L15__syn__probe__sel__lam1__lr0.001")


def test_plan_lists_two_prompts_per_stored_adapter_and_estimates_hours():
    cells = S1.plan([_setting(STEMS[0]), _setting(STEMS[2], seeds=(400, 402))])
    assert len(cells) == 10 and [c["seed"] for c in cells[:6]] == [400, 400, 401, 401, 402, 402]
    assert cells[0]["key"] == "cfT__" + STEMS[0] + "__s400__neutral" and cells[1]["prompt"] == "directive"
    assert cells[0]["arm"] == STEMS[0] + "__s400"
    assert {c["family"] for c in cells} == {"F1", "F2"}
    est = S1.estimate(cells, {("granite3b", "F1"): 300.0, ("sc2_3b", "F2"): 100.0})
    assert est["n_cells"] == 10 and est["per_model"]["granite3b"]["gpu_hours"] == 0.5
    assert est["per_model"]["sc2_3b"]["gpu_hours"] == pytest.approx(400 / 3600, abs=0.01) and est["gpu_hours"] == 0.61
    assert S1.estimate(cells, {})["per_model"]["granite3b"]["n_unknown"] == 6


def test_output_tree_guard_refuses_the_stored_trees(tmp_path):
    for bad in ("runs", "runs_next", "runs_confirm", "runs_confirm2"):
        with pytest.raises(SystemExit):
            S1.check_out(str(tmp_path / bad), str(tmp_path / "confirm"))
    with pytest.raises(SystemExit):
        S1.check_out(str(tmp_path / "confirm"), str(tmp_path / "confirm"))
    assert S1.check_out(str(tmp_path / "runs_s1b"), str(tmp_path / "confirm")).endswith("runs_s1b")


@pytest.mark.skipif(not os.path.exists(S1.RULE_JSON) or not os.path.isdir(S1.DEFAULT_CONFIRM),
                    reason="rule_compare.json or the confirm tree not on this machine")
def test_dry_run_on_the_real_settings_writes_nothing(tmp_path, capsys):
    out = str(tmp_path / "runs_s1b")
    code = S1.main(["--dry-run", "--out", out])
    assert code == 0 and not os.path.exists(out)
    text = capsys.readouterr().out
    summary = json.loads(text[text.index("{"):])
    with open(S1.RULE_JSON, encoding="utf-8") as fh:
        n_settings = json.load(fh)["confirm_oos"]["n_s1b_settings"]
    assert summary["n_settings"] == n_settings and summary["n_cells"] == 6 * n_settings
    assert summary["gpu_hours"] > 0 and all(v["n_unknown"] == 0 for v in summary["per_model"].values())
    assert text.count("cfT__") == summary["n_cells"]
