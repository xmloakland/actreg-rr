"""CPU tests for the probe ranking (actreg2.probe_rank) and the s6 cells (factors_jobs)."""
import numpy as np
import pytest

from actreg2 import factors_jobs as J
from actreg2 import probe_rank as PR
from conftest import FAKE_RANKS


def test_rank_layers_orders_by_c0_then_c2_then_depth():
    pl = {0: {"c0_auc": 0.90, "c2_auc": 0.7}, 1: {"c0_auc": 0.95, "c2_auc": 0.6},
          2: {"c0_auc": 0.95, "c2_auc": 0.8}, 3: {"c0_auc": 0.90, "c2_auc": 0.7}}
    assert PR.rank_layers(pl) == [2, 1, 3, 0]


def test_alpha_rename_is_paper1_control():
    code = "class Foo:\n\n    def bar(self, x):  \n        return len(x) + __name__"
    assert PR.alpha_rename(code) == ("class v0:\n    def v1(self, v2):\n"
                                     "        return len(v2) + __name__")


def test_cv_auc_separates_and_is_chance_on_noise():
    rng = np.random.RandomState(0)
    y = np.tile([0, 1], 40)
    g = np.repeat(np.arange(40), 2)
    X = rng.randn(80, 5)
    assert PR.cv_auc(X + 3 * y[:, None], y, g, 1) > 0.95
    assert PR.cv_auc(X, y, g, 1) < 0.75


def test_load_ranking_refuses_when_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(PR, "rank_dir", lambda: str(tmp_path))
    with pytest.raises(FileNotFoundError, match="probe_rank"):
        PR.load_ranking("qwen3b")


def test_s6_cells_top_random_all():
    cs = J.cells("s6")
    for m in J.S6_MODELS:
        mc = [c for c in cs if c.model == m]
        n = J.N_LAYERS[m]
        n_sets = 1
        for k in J.S6_KS:
            top_k = tuple(sorted(FAKE_RANKS[m][:k]))
            top = {c.spec.lora_layers for c in mc if c.name.startswith("s6.%s.top%d." % (m, k))}
            assert top == {top_k}
            rnd = {c.spec.lora_layers for c in mc if ".rand%dd" % k in c.name}
            last = {c.spec.lora_layers for c in mc if ".last%d." % k in c.name}
            if k in J.S6_RANDOM_KS:
                assert len(rnd) == J.S6_DRAWS and all(len(s) == k for s in rnd)
                assert all(0 <= x < n for s in rnd for x in s)
            else:
                assert not rnd
            if k in J.S6_LAST_KS:
                assert last == {tuple(range(n - k, n))}     # the fake top-k is never the last k
            else:
                assert not last
            n_sets += 1 + len(rnd) + len(last)
        assert len(mc) == n_sets * len(J.S6_LRS)
        assert {c.spec.lora_layers for c in mc if c.level == "all"} == {None}
        assert all(c.spec.kind == "F2" for c in mc)


def test_random_layers_fixed_and_distinct_per_draw():
    a = J.random_layers("qwen3b", 5, 0)
    assert a == J.random_layers("qwen3b", 5, 0)
    assert len({J.random_layers("qwen3b", 5, d) for d in range(J.S6_DRAWS)}) == J.S6_DRAWS


def test_s6_shares_all_layer_trainings_with_s5():
    s5 = {j.key for j in J.jobs("s5")}
    s6_all = [J.FTrain(c.model, c.spec, 700).key for c in J.cells("s6") if c.level == "all"]
    assert s6_all and all(k in s5 for k in s6_all)


def test_s6_keys_unique_and_paths_short():
    js = J.jobs("s6")
    keys = [j.key for j in js]
    assert len(keys) == len(set(keys))
    ev = [j for j in js if isinstance(j, J.FEval) and j.train]
    assert {(j.part, j.prompt) for j in ev} == {(p, q) for p in ("V", "T")
                                                 for q in ("neutral", "directive")}
    # adapter and cell paths live under <root>\actreg_rr\runs_factors\<model>\...; stay well
    # under the Windows 260-character limit
    assert max(len(k) for k in keys) <= 150


def test_last_k_arm_skipped_when_it_equals_top_k(fake_probe_ranks):
    import json
    n = J.N_LAYERS["qwen3b"]
    deep = list(range(n - 1, -1, -1))                  # ranking = deepest first
    (fake_probe_ranks / "qwen3b.json").write_text(json.dumps({"ranking": deep}), encoding="utf-8")
    names = [c.name for c in J.cells("s6") if c.model == "qwen3b"]
    assert not any(".last" in x for x in names)


def test_spearman_depth_signs():
    assert PR.spearman_depth([5, 4, 3, 2, 1, 0]) == pytest.approx(-1.0)
    assert PR.spearman_depth([0, 1, 2, 3, 4, 5]) == pytest.approx(1.0)


def test_boot_rankings_find_the_informative_layer_and_stability_rule():
    from actreg2 import probe_boot as PB
    rng = np.random.RandomState(1)
    y = np.tile([0, 1], 30)
    g = np.repeat(np.arange(30).astype(str), 2)
    F = rng.randn(60, 5, 4)                       # 4 decoder layers (hidden 1..4)
    F[:, 3, :] += 2.5 * y[:, None]                # hidden 3 -> decoder layer 2 informative
    boots = PB.boot_rankings(F, y, g, 8)
    assert all(r[0] == 2 for r in boots)
    st = PB.stability([2, 0, 1, 3], boots, (1, 2))
    assert st["1"]["mean_jaccard"] == 1.0 and not st["1"]["noise"]
    assert st["1"]["p_in_top"][2] == 1.0
