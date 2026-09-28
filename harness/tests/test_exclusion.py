"""The pre-registered rule for non-finite training runs (plan §4.2, manuscript §5)."""
import json
import os

import pytest

from actreg2 import config as K
from actreg2 import design as D
from actreg2 import run as R
from actreg2 import store as S


@pytest.fixture()
def out(tmp_path, monkeypatch):
    monkeypatch.setattr(K, "OUT", str(tmp_path / "runs"))
    return tmp_path


def test_replacement_seed_takes_the_excluded_slot(out):
    S.write_json(S.exclusion_path("qwen3b", "F2", 103), {})
    seeds = D.seeds_for("qwen3b", "F2", 100, 48)
    assert len(seeds) == 48 and 103 not in seeds and seeds[-1] == 148
    assert D.seeds_for("qwen3b", "F1", 100, 48) == list(range(100, 148))   # per family


def test_pilot_exclusions_do_not_count_against_the_confirmatory_cap(out):
    for s in (50, 51, 52, 60, 0):
        S.write_json(S.exclusion_path("qwen3b", "F2", s), {})
    assert D.seeds_for("qwen3b", "F2", 100, 48) == list(range(100, 148))


def test_more_than_ten_percent_halts(out):
    for s in range(100, 106):                     # 6 > max(1, 48 // 10) = 4
        S.write_json(S.exclusion_path("qwen3b", "F2", s), {})
    with pytest.raises(SystemExit):
        D.seeds_for("qwen3b", "F2", 100, 48)


def test_runner_turns_a_nonfinite_run_into_an_exclusion(out, monkeypatch):
    from actreg2.trainer import NonFiniteError

    class FakeSession:
        frozen = {}

        def train(self, job):
            if job.seed == 101:
                raise NonFiniteError("nan at step 3")
            path = S.adapter_path(job)
            open(path, "wb").write(b"x")
            S.write_json(S.sidecar(job), {"pt_sha256": S.file_sha256(path)})

        def check_distinct(self, trains):
            return {"a-b": 1.0}

        def evaluate(self, job):
            S.write_json(S.cell_path(job), {"meta": {}, "summary": {}})

    jobs = D._core_cells("qwen3b", "F2", 1.0, 3e-4, [100, 101])
    res = R.execute(jobs, FakeSession())
    assert res["excluded_groups"] == 1
    assert S.excluded_seeds("qwen3b", "F2") == {101}
    # none of seed 101's cells were evaluated; all of seed 100's were
    ev = [j for j in jobs if isinstance(j, D.Eval)]
    assert all(os.path.exists(S.cell_path(j)) == ("__s100" in j.arm) for j in ev)
    led = [json.loads(l) for l in open(os.path.join(K.OUT, "ledger.jsonl"))]
    assert any(r["kind"] == "nonfinite" and r["seed"] == 101 for r in led)


def test_torn_ledger_line_is_skipped(out):
    S.ledger({"kind": "distinct", "model": "m", "family": "F1", "seed": 1, "min_diff": 1.0,
              "shas": ["a"]})
    with open(os.path.join(K.OUT, "ledger.jsonl"), "a") as fh:
        fh.write('{"kind": "distinct", "mod')        # a crash mid-append
    assert S.distinct_recorded("m", "F1", 1, ["a"])
    assert not S.distinct_recorded("m", "F1", 1, ["b"])     # retrained adapters re-check
