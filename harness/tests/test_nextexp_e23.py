"""CPU tests for priorities 4-5 of the exploratory queue (E2 per-model lambda x lr; E3 edit
depth and multi-layer edits)."""
import json
import os

import numpy as np
import pytest
import torch

from actreg2 import config as K
from actreg2 import design as D
from actreg2 import nextexp as NX
from actreg2 import run as R
from actreg2 import trainer as T
from actreg2.modeling import get_layers

from test_nextexp import _hs, _ids, _perturb


# --------------------------------------------------------------------- layer convention
def test_hidden_index_maps_to_the_output_of_layer_h_minus_1(model, tok, probe):
    """hidden index h == HF hidden_states[h] == output of decoder layer h - 1, the same map
    as modeling.Probe (l_star 3 -> layer 2); an edit at hidden h changes exactly that
    layer's output and nothing upstream."""
    assert probe.layer == NX.hidden_to_layer(probe.l_star)
    ids = _ids(tok)
    base = _hs(model, ids)
    with torch.no_grad():
        hf = model(input_ids=ids, output_hidden_states=True).hidden_states
    n = len(get_layers(model))
    for h in range(n):              # the last HF state has the final norm applied
        assert torch.equal(hf[h], base[h]), h
    for h in range(1, n + 1):
        iv = NX.make_intervention(model, NX.Spec("F1", "task", 0.0, 1e-3,
                                                 edit_layer=NX.hidden_to_layer(h)),
                                  probe.layer, seed=0)
        _perturb(iv)
        with iv.active():
            hs = _hs(model, ids)
        for k in range(h):
            assert torch.equal(hs[k], base[k]), (h, k)
        assert not torch.allclose(hs[h], base[h]), h


def test_model_tables_match_the_frozen_probes():
    for m, h in NX.PROBE_HIDDEN.items():
        d = np.load(os.path.join(K.PROBES, m + ".npz"))
        assert int(d["l_star"]) == h
        assert NX.read_layer_of(m) == h - 1
    assert NX.read_layer_of(NX.MODEL) == NX.READ_LAYER
    assert NX.depth_hidden("qwen7b") == 20 and NX.depth_hidden("sc2_3b") == 22
    assert NX.depth_hidden("qwen3b") == 26          # the reference depth is qwen3b's own


# --------------------------------------------------------------------- multi-edit
def test_multi_edit_attaches_exactly_the_requested_edits(model, tok, probe):
    ids = _ids(tok)
    base = _hs(model, ids)
    layers = get_layers(model)
    n0 = [len(l._forward_hooks) for l in layers]
    d = model.config.hidden_size
    # edits that include the read layer: no separate read hook; stash = the edited stream
    iv = NX.make_intervention(model, NX.Spec("F1", "probe", 3.0, 1e-3, edit_layers=(0, 2)),
                              probe.layer, seed=0)
    assert iv.edit_layers == (0, 2) and sorted(iv.edits) == [0, 2]
    assert iv.n_params() == 2 * 2 * 8 * d and len(iv.parameters()) == 4
    _perturb(iv)
    with iv.active():
        hooked = [i for i, l in enumerate(layers) if len(l._forward_hooks) > n0[i]]
        assert hooked == [0, 2]
        assert all(len(l._forward_hooks) - n0[i] <= 1 for i, l in enumerate(layers))
        hs = _hs(model, ids)
        assert torch.equal(hs[0], base[0]) and not torch.allclose(hs[1], base[1])
        assert torch.allclose(iv.stash["h"], hs[probe.layer + 1].float())
    assert [len(l._forward_hooks) for l in layers] == n0
    # edits all before the read layer: one read hook is added at the read layer
    iv2 = NX.make_intervention(model, NX.Spec("F1", "task", 0.0, 1e-3, edit_layers=(0, 1)),
                               probe.layer, seed=0)
    _perturb(iv2)
    with iv2.active():
        hooked = [i for i, l in enumerate(layers) if len(l._forward_hooks) > n0[i]]
        assert hooked == [0, 1, 2]
        hs = _hs(model, ids)
        assert torch.allclose(iv2.stash["h"], hs[probe.layer + 1].float())
    assert [len(l._forward_hooks) for l in layers] == n0
    # misuse is refused
    with pytest.raises(ValueError):          # edit after the read layer: no L_align gradient
        NX.make_intervention(model, NX.Spec("F1", "probe", 3.0, 1e-3, edit_layers=(1, 3)),
                             probe.layer)
    LI = NX._intervention_classes()
    for kw in ({"edit_layers": (1,)}, {"edit_layers": (1, 1)}, {"edit_layers": (0, 9)},
               {"edit_layers": (0, 1), "edit_layer": 1}):
        with pytest.raises(ValueError):
            LI(model, "F1", probe.layer, **kw)
    with pytest.raises(ValueError):
        LI(model, "F2", probe.layer, edit_layers=(0, 1))


def test_multi_edit_is_the_sum_of_single_edits(model, tok, probe):
    """Each edit of a multi-edit is an independent rank-8 F1 edit on its layer's output:
    with only one edit non-zero, the multi-edit equals that single edit exactly."""
    ids = _ids(tok)
    multi = NX.make_intervention(model, NX.Spec("F1", "task", 0.0, 1e-3, edit_layers=(0, 1, 2)),
                                 probe.layer, seed=0)
    single = NX.make_intervention(model, NX.Spec("F1", "task", 0.0, 1e-3, edit_layer=1),
                                  probe.layer, seed=0)
    _perturb(single)
    st = multi.state()
    st["L1"] = single.state()
    multi.load(st)
    with multi.active():
        a = model(input_ids=ids).logits
    with single.active():
        b = model(input_ids=ids).logits
    assert torch.equal(a, b)
    # and two non-zero edits compose (differ from either alone)
    other = NX.make_intervention(model, NX.Spec("F1", "task", 0.0, 1e-3, edit_layer=0),
                                 probe.layer, seed=0)
    _perturb(other, seed=5)
    st["L0"] = other.state()
    multi.load(st)
    with multi.active():
        c = model(input_ids=ids).logits
    assert not torch.allclose(c, a)
    with pytest.raises(ValueError):
        multi.load({"L0": st["L0"]})


def test_multi_edit_training_and_roundtrip(model, tok, probe, rows, tmp_path):
    ex, _ = T.build_examples(tok, rows[:4], model.device)
    ones = np.ones(4)
    ivs = {}
    for obj, lam in (("task", 0.0), ("probe", 10.0)):
        spec = NX.Spec("F1", obj, lam, 1e-2, edit_layers=(0, 1, 2))
        iv, diag = T.train_one(model, ex, ones, probe, family="F1", objective=obj, lam=lam,
                               seed=3, steps=8, lr=1e-2,
                               make_iv=lambda s=spec: NX.make_intervention(model, s, probe.layer))
        assert diag["n_params"] == 3 * 2 * 8 * model.config.hidden_size
        for e in (0, 1, 2):                       # every edit received gradient
            assert iv.edits[e].B.weight.abs().sum() > 0
        path = str(tmp_path / (obj + ".pt"))
        NX.save_iv(iv, path, {"k": obj})
        iv2 = NX.load_iv(model, path)
        assert iv2.edit_layers == (0, 1, 2) and iv2.edit_layer is None
        assert torch.equal(iv.flat(), iv2.flat())
        with iv.active():
            a = model(input_ids=_ids(tok)).logits
        with iv2.active():
            b = model(input_ids=_ids(tok)).logits
        assert torch.equal(a, b)
        ivs[obj] = iv
    assert not torch.equal(ivs["task"].flat(), ivs["probe"].flat())


# --------------------------------------------------------------------- cells, keys, counts
def test_priority_4_and_5_cells():
    cells = NX.all_cells()
    p4 = [c for c in cells if c.priority == 4]
    for m in ("qwen7b", "sc2_3b", "granite3b"):
        mc = [c for c in p4 if c.model == m]
        tr = [c.spec for c in mc if c.spec is not None]
        assert len(tr) == 8 and sum(c.spec is None for c in mc) == 1
        assert {(s.objective, s.lam, s.lr) for s in tr} == (
            {("task", 0.0, lr) for lr in (3e-4, 1e-3)}
            | {("probe", lam, lr) for lam in (1.0, 3.0, 10.0) for lr in (3e-4, 1e-3)})
        assert {s.edit_layer for s in tr} == {NX.PROBE_HIDDEN[m] - 1}
        assert all(s.family == "F1" and s.corpus == "syn" and s.edit_layers is None for s in tr)
    p5 = {c.name: c for c in cells if c.priority == 5}
    assert p5["E3d.qwen7b.P3"].spec.edit_layer == 19 and p5["E3d.sc2_3b.T"].spec.edit_layer == 21
    assert p5["E3m.qwen3b.P3"].spec.edit_layers == (15, 20, 25)
    assert p5["E3m.qwen7b.T"].spec.edit_layers == (13, 19, 25)
    assert p5["E3m.sc2_3b.P3"].spec.edit_layers == (15, 21, 25)
    assert p5["E3r.qwen3b.T"].spec.edit_layer == 25
    for c in p5.values():
        assert c.spec.lr == 1e-3 and c.spec.lam in (0.0, 3.0)
    assert len(p5) == 12
    # no cell name is reused across priorities or models
    assert len({c.name for c in cells}) == len(cells)


def test_keys_have_no_collisions_and_encode_everything():
    js = NX.jobs()
    pairs = [(j.model, j.key) for j in js]
    assert len(set(pairs)) == len(pairs)
    keys = [j.key for j in js]
    assert len(set(keys)) == len(keys)                 # unique even without the model dir
    for j in js:
        if isinstance(j, NX.XTrain) and NX.priority_of(j) >= 4:
            assert j.seed in range(300, 305)
            assert j.key.startswith("nx__%s__F1@L" % j.model)
    # model, edit indices, lambda, lr and seed each change the key
    k = lambda m="qwen7b", lam=3.0, lr=1e-3, s=300, **sp: NX.XTrain(m, NX.Spec(
        "F1", "probe" if lam else "task", lam, lr, **(sp or {"edit_layer": 25})), s).key
    variants = [k(), k(m="sc2_3b"), k(lam=1.0), k(lam=0.0), k(lr=3e-4), k(s=301),
                k(edit_layer=19), k(edit_layers=(13, 19, 25)), k(edit_layers=(15, 20, 25))]
    assert len(set(variants)) == len(variants)
    assert "F1@L13.19.25" in k(edit_layers=(13, 19, 25))
    # base cells: the qwen3b key is unchanged; other models get their own
    b = {NX.XEval(m, "base", "neutral").key for m in ("qwen3b", "qwen7b", "sc2_3b", "granite3b")}
    assert len(b) == 4 and "nxbench__base__neutral" in b
    # disjoint from every confirmatory key and seed range
    fz = {"n_confirm": 60, "F2": {"lambda": 0.3, "lr": 3e-4},
          "rq3": {m: {"lambda": 1.0} for m in ("qwen7b", "sc2_3b", "granite3b")}}
    core = {j.key for bl in "1234" for j in D.block_jobs(bl, fz)}
    assert not core & set(keys)
    assert set(NX.SEEDS_E).isdisjoint(set().union(*map(set, K.SEEDS.values())) | set(NX.SEEDS))


def test_dry_run_priorities_4_5_and_seed_override(tmp_path, monkeypatch):
    monkeypatch.setattr(K, "OUT", str(tmp_path / "nx"))
    dr = NX.dry_run(None, [4, 5])
    assert set(dr) == {"4", "5", "total"}
    assert (dr["4"]["train"], dr["4"]["eval"]) == (3 * 8 * 5, 3 * (8 * 5 * 2 + 2))
    assert (dr["5"]["train"], dr["5"]["eval"]) == (12 * 5, 12 * 10)
    assert dr["4"]["gpu_hours"] <= 20 and not dr["4"]["over_budget"]
    assert dr["5"]["gpu_hours"] <= 10 and not dr["5"]["over_budget"]
    assert set(dr["4"]["by_model"]) == {"qwen7b", "sc2_3b", "granite3b"}
    assert dr["4"]["by_model"]["qwen7b"]["gpu_hours"] > 2 * dr["4"]["by_model"]["sc2_3b"]["gpu_hours"]
    # 7B eval ~410 s, 3B ~165 s
    e7 = NX.XEval("qwen7b", "x", "neutral", NX.Spec("F1", "task", 0.0, 1e-3, edit_layer=25))
    assert 400 < e7.minutes() * 60 < 420
    # --seeds-per-cell: P3 at 6 seeds; defaults unchanged
    assert NX.parse_nseeds("3:6") == {3: 6} and NX.parse_nseeds("6") == 6
    assert NX.parse_nseeds(None) is None
    d3 = NX.dry_run(None, 3, {3: 6})["3"]
    assert (d3["train"], d3["eval"]) == (60, 120) and d3["seeds"] == list(range(200, 206))
    assert NX.dry_run(None, 3)["3"]["train"] == 120
    assert NX.seeds_of(4, 6) == NX.SEEDS_E and NX.seeds_of(1, {3: 6}) == NX.SEEDS
    # the queue order: priorities ascending, one block per model within a priority
    js = NX.jobs([4, 5])
    pri = [NX.priority_of(j) for j in js]
    assert pri == sorted(pri)
    for p in (4, 5):
        ms = [j.model for j in js if NX.priority_of(j) == p]
        runs = [m for i, m in enumerate(ms) if i == 0 or ms[i - 1] != m]
        assert len(runs) == len(set(runs))


def test_cli_accepts_priority_lists(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ACTREG2_OUT", str(tmp_path / "runs_next"))
    monkeypatch.setattr(K, "OUT", K.OUT)
    NX.main(["--dry-run", "--priority", "4,5"])
    out = capsys.readouterr().out
    dr = json.loads(out[out.index("{"):])
    assert set(dr) == {"4", "5", "total"}
    NX.main(["--dry-run", "--priority", "1", "3", "--seeds-per-cell", "3:6"])
    out = capsys.readouterr().out
    dr = json.loads(out[out.index("{"):])
    assert set(dr) == {"1", "3", "total"} and dr["3"]["train"] == 60 and dr["1"]["train"] == 60
    with pytest.raises(SystemExit):
        NX.main(["--dry-run", "--priority", "7"])


# --------------------------------------------------------------------- runner + report (smoke)
def test_runner_and_report_for_priorities_4_5(tmp_path, monkeypatch, tok, model, probe):
    out = tmp_path / "runs_next"
    monkeypatch.setenv("ACTREG2_OUT", str(out))
    monkeypatch.setattr(K, "OUT", str(out))
    monkeypatch.setattr(R, "SMOKE", True)
    # the tiny model (4 layers, probe at hidden 3) stands in for every model
    monkeypatch.setattr(NX, "PROBE_HIDDEN", {"qwen3b": 3, "qwen7b": 3})
    monkeypatch.setattr(NX, "N_LAYERS", {"qwen3b": 4, "qwen7b": 4})
    monkeypatch.setattr(NX, "DEPTH_REL", 0.5)
    monkeypatch.setattr(NX, "E2_MODELS", ("qwen7b",))
    monkeypatch.setattr(NX, "E2_LAMS", (3.0,))
    monkeypatch.setattr(NX, "E2_LRS", (1e-3,))
    monkeypatch.setattr(NX, "E3_DEPTH_MODELS", ("qwen7b",))
    monkeypatch.setattr(NX, "E3_MULTI_HIDDEN", {"qwen3b": (1, 2, 3), "qwen7b": (1, 3)})
    monkeypatch.setattr(NX, "SEEDS_E", [300, 301])
    monkeypatch.setattr(NX, "all_cells", lambda: NX.e2_cells() + NX.e3_cells())
    monkeypatch.setattr(R.Session, "loader", staticmethod(lambda m: (tok, model, probe)))
    fzp = tmp_path / "frozen" / "design.json"
    fzp.parent.mkdir()
    fz = {"n_confirm": 2, "F2": {"lambda": 0.3, "lr": 3e-4, "loss_scale": 1.0, "grad_ckpt": False},
          "rq3": {"qwen7b": {"lambda": 1.0}}}
    fzp.write_text(json.dumps(fz))
    monkeypatch.setattr(D, "FROZEN", str(fzp))

    names = {c.name for c in NX.all_cells()}
    assert {"E2.qwen7b.BASE", "E2.qwen7b.T.lr1e-3", "E2.qwen7b.P3.lr1e-3", "E3d.qwen7b.T",
            "E3m.qwen3b.P3", "E3m.qwen7b.T", "E3r.qwen3b.P3"} <= names
    NX.main(["--priority", "4", "5"])
    st = NX.status(fz)
    assert all(v["done"] == v["jobs"] for v in st.values()), st
    side = json.load(open(NX.sidecar(NX.XTrain("qwen3b", NX.Spec(
        "F1", "probe", 3.0, 1e-3, edit_layers=(0, 1, 2)), 300))))
    assert side["edit_layers"] == [0, 1, 2] and side["edit_hidden"] == [1, 2, 3]
    assert side["read_hidden"] == 3 and side["tau"] is not None
    side = json.load(open(NX.sidecar(NX.XTrain("qwen7b", NX.Spec(
        "F1", "task", 0.0, 1e-3, edit_layer=1), 301))))
    assert side["edit_hidden"] == [2] and side["edit_layers"] is None
    assert os.path.exists(os.path.join(str(out), "qwen7b", "cells", "nxbench__base-qwen7b__neutral.json"))

    monkeypatch.setattr(NX, "CONTRASTS", [])           # the priority 1-3 cells are not run here
    rep = NX.report(fz, core_out=None, allow_smoke=True)
    e2 = rep["e2"]["qwen7b"]
    assert e2["base_pass"] is not None and e2["base_src"] == "E2 BASE cell"
    assert [r["cell"] for r in e2["rows"]] == ["E2.qwen7b.T.lr1e-3", "E2.qwen7b.P3.lr1e-3"]
    assert e2["rows"][1]["anchor"]["neutral pass"]["n"] == 2
    assert e2["calibration"][0]["complete"] and e2["jointwin_rule_lambda"] == 1.0
    d = {r["cell"]: r for r in rep["e3"]["depth"] + rep["e3"]["multi"]}
    assert d["E3d.qwen7b.P3"]["ref"].startswith("PAIRED: E2.qwen7b.P3.lr1e-3")
    assert d["E3m.qwen3b.T"]["ref"].startswith("PAIRED: E3r.qwen3b.T")
    assert d["E3m.qwen3b.T"]["diff"]["neutral pass"]["n"] == 2
    assert d["E3d.qwen7b.T"]["edit_hidden"] == [2] and d["E3m.qwen7b.T"]["edit_hidden"] == [1, 3]
    md = open(os.path.join(str(out), "NEXT_RESULTS.md"), encoding="utf-8").read()
    for s in ("## E2 (priority 4)", "Collapse-preventing calibration rule",
              "## E3 (priority 5)", "### Multi-layer edits", "| E3m.qwen3b.P3 | 1,2,3 | 3 |"):
        assert s in md, s


def test_core_references_are_read_only_and_labelled_unpaired(tmp_path, monkeypatch):
    """With no E2 / E3r cells, the E3 reference falls back to the confirmatory cells, read
    only, as an UNPAIRED (Welch) comparison; the probe reference flags its lambda."""
    core = tmp_path / "runs"
    fz = {"n_confirm": 2, "rq3": {"qwen7b": {"lambda": 1.0}}}
    sha = __import__("actreg2.store", fromlist=["sha"]).sha(fz)
    cdir = core / "qwen7b" / "cells"
    cdir.mkdir(parents=True)
    for s, p in ((100, 0.1), (101, 0.3)):
        for obj, gate, lam in (("task", None, 0.0), ("probe", "sel", 1.0)):
            arm = D.Train("qwen7b", "F1", obj, gate, lam, 1e-3, s).key
            for pr in ("neutral", "directive"):
                (cdir / ("bench__%s__%s.json" % (arm, pr))).write_text(json.dumps(
                    {"meta": {"frozen_sha": sha, "smoke": False},
                     "summary": {"pass": p, "joint": p / 2}}))
    before = sorted(os.listdir(cdir))
    a = {"neutral": {300: {"pass": 0.5, "joint": 0.2}, 301: {"pass": 0.7, "joint": 0.3}},
         "directive": {300: {"pass": 0.5, "joint": 0.2}, 301: {"pass": 0.7, "joint": 0.3}}}
    res = {"E3d.qwen7b.T": a, "E3d.qwen7b.P3": a}
    for obj in ("task", "probe"):
        label, ref, paired = NX._pick_ref(a, NX._e3_refs(res, str(core), fz, "qwen7b", obj))
        assert label.startswith("UNPAIRED: confirmatory block-4") and paired is False
        assert sorted(ref["neutral"]) == [100, 101]
        if obj == "probe":
            assert "lam 1 (NOT 3)" in label
    assert sorted(os.listdir(cdir)) == before
    assert NX._pick_ref(a, NX._e3_refs(res, None, fz, "qwen7b", "task")) == (None, None, None)
