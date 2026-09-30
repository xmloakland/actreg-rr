import numpy as np
import pytest
import torch
import torch.nn.functional as F

from actreg2 import config as K
from actreg2 import gate as G
from actreg2 import trainer as T
from actreg2.families import ResidualEdit
from actreg2.modeling import get_layers

N_ROWS, STEPS = 6, 12


# ---------------------------------------------------------------------------- gate
def test_bisection_hits_every_design_target():
    s = np.random.RandomState(0).normal(3.0, 1.2, size=90)
    for lab, tgt in K.GATE_TARGETS.items():
        tau = G.tau_for_target(s, tgt)
        assert abs(G.gates_at(s, tau).mean() - tgt) < 1e-9, lab
    taus = G.plan_taus(s)
    assert taus["sel"]["tau"] < taus["sat"]["tau"]


def test_gate_mean_is_monotone_in_tau():
    s = np.random.RandomState(1).normal(0, 2, size=50)
    m = [G.gates_at(s, t).mean() for t in np.linspace(-10, 10, 41)]
    assert all(b >= a for a, b in zip(m, m[1:]))
    interior = [x for x in m if 1e-9 < x < 1 - 1e-9]       # away from float64 saturation
    assert len(interior) > 20 and all(b > a for a, b in zip(interior, interior[1:]))


def test_paper1_frozen_tau_regime_is_recoverable():
    # paper 1: frozen tau 2.7314 gave mean gate 0.18757 on the real corpus. On any score
    # vector, bisecting to that mean must return a tau that reproduces it.
    s = np.random.RandomState(2).normal(3.5, 0.6, size=90)
    g0 = G.gates_at(s, 2.7314045429).mean()
    tau = G.tau_for_target(s, g0)
    assert abs(tau - 2.7314045429) < 1e-6


def test_gate_guards():
    with pytest.raises(G.GateCollapseError):
        G.assert_gate_healthy(np.full(10, 1e-4), tau=0.0)
    with pytest.raises(G.GateCollapseError):
        G.assert_gate_healthy(np.full(10, 0.30), tau=0.0, target=0.19)
    st = G.assert_gate_healthy(np.full(10, 0.19), tau=0.0, target=0.19)
    assert st["mean"] == pytest.approx(0.19)


def test_base_scores_do_not_depend_on_an_attached_family(model, tok, probe, rows):
    # the gate is computed on the UN-intervened model; plan §3.2 relies on this
    s = G.base_scores(tok, model, rows[:3], probe)
    assert s.shape == (3,) and np.isfinite(s).all()


# ---------------------------------------------------------------------------- trainer
@pytest.fixture()
def setup(model, tok, probe, rows):
    ex, kept = T.build_examples(tok, rows[:N_ROWS], model.device)
    assert kept == list(range(N_ROWS))
    gates = np.linspace(0.1, 0.9, N_ROWS)
    return model, ex, gates, probe


def test_sham_direction_is_unit_orthogonal_and_per_seed(probe):
    a, b = T.orthonormal_to(probe.w, 0), T.orthonormal_to(probe.w, 1)
    for v in (a, b):
        assert abs(float(v.norm()) - 1) < 1e-5 and abs(float(v @ probe.w)) < 1e-5
    assert not torch.allclose(a, b)


def test_training_touches_only_the_intervention(setup):
    model, ex, gates, probe = setup
    before = {n: p.detach().clone() for n, p in model.state_dict().items()}
    for fam in ("F1", "F2"):
        iv, d = T.train_one(model, ex, gates, probe, family=fam, objective="probe", lam=3.0,
                            seed=0, steps=STEPS)
        assert d["steps"] == STEPS and d["l_align_head"] is not None
        assert float(iv.flat().abs().sum()) > 0
    after = model.state_dict()
    assert all(torch.equal(before[n], after[n]) for n in before)
    assert all(not p.requires_grad for p in model.parameters())


def test_same_seed_is_deterministic_and_objectives_differ(setup):
    model, ex, gates, probe = setup
    ivs = {}
    for obj, lam in (("task", 0.0), ("probe", 3.0), ("sham", 3.0)):
        a, _ = T.train_one(model, ex, gates, probe, family="F1", objective=obj, lam=lam,
                           seed=5, steps=STEPS)
        b, _ = T.train_one(model, ex, gates, probe, family="F1", objective=obj, lam=lam,
                           seed=5, steps=STEPS)
        assert torch.equal(a.flat(), b.flat()), obj
        ivs[obj] = a
    diffs = T.assert_distinct(ivs, 5)
    assert min(diffs.values()) > 0


def test_objective_argument_validation(setup):
    model, ex, gates, probe = setup
    with pytest.raises(ValueError):
        T.train_one(model, ex, gates, probe, family="F1", objective="task", lam=1.0, seed=0)
    with pytest.raises(ValueError):
        T.train_one(model, ex, gates, probe, family="F1", objective="probe", lam=0.0, seed=0)


def test_probe_objective_pushes_the_stream_toward_the_probe(setup):
    model, ex, gates, probe = setup
    ones = np.ones(len(ex))
    _, d_task = T.train_one(model, ex, ones, probe, family="F1", objective="task", lam=0.0,
                            seed=1, steps=40, lr=1e-2)
    _, d_probe = T.train_one(model, ex, ones, probe, family="F1", objective="probe", lam=10.0,
                             seed=1, steps=40, lr=1e-2)
    assert d_probe["l_align_tail"] < d_probe["l_align_head"]


def _paper1_train_one(model, examples, gates, probe, *, arm, lam, seed, steps, lr):
    """Verbatim transcription of paper 1's p3_exp/train.py::train_one optimisation path
    (device-generic, diagnostics removed). The paper-2 trainer must match it exactly."""
    torch.manual_seed(seed); np.random.seed(seed)
    reft = ResidualEdit(model.config.hidden_size, 8).float().to(model.device)
    layer = get_layers(model)[probe.layer]
    stash = {}

    def hook(m, i, o):
        if isinstance(o, tuple):
            h = reft(o[0].float()); stash["h"] = h; return (h.to(o[0].dtype),) + o[1:]
        h = reft(o.float()); stash["h"] = h; return h.to(o.dtype)
    handle = layer.register_forward_hook(hook)
    g = torch.Generator().manual_seed(1000 + seed)
    v = torch.randn(probe.w.shape, generator=g).float()
    v = v - (v @ probe.w) / (probe.w @ probe.w) * probe.w
    sham_dir = v / v.norm() if arm == "A5" else None
    opt = torch.optim.Adam(reft.parameters(), lr=lr)
    order = list(range(len(examples)))
    step = 0
    while step < steps:
        np.random.shuffle(order)
        for idx in order:
            if step >= steps:
                break
            ids, labels = examples[idx]
            opt.zero_grad()
            out = model(input_ids=ids, labels=labels)
            l = out.loss.float()
            if lam > 0:
                ht = stash["h"][0][labels[0] != -100]
                if ht.shape[0] > 0:
                    z = (ht - probe.mu) / probe.sd
                    score = z @ sham_dir if arm == "A5" else z @ probe.w + probe.b
                    l = l + lam * gates[idx] * F.softplus(-score).mean()
            l.backward(); opt.step()
            step += 1
    handle.remove()
    return reft.A.weight.detach().clone(), reft.B.weight.detach().clone()


@pytest.mark.parametrize("arm,obj,lam", [("A3", "probe", 3.0), ("A4", "task", 0.0),
                                         ("A5", "sham", 3.0)])
def test_f1_reproduces_paper1_training_bit_for_bit(setup, arm, obj, lam):
    model, ex, gates, probe = setup
    A, B = _paper1_train_one(model, ex, gates, probe, arm=arm, lam=lam, seed=2, steps=STEPS,
                             lr=K.F1_LR)
    iv, _ = T.train_one(model, ex, gates, probe, family="F1", objective=obj, lam=lam,
                        seed=2, steps=STEPS, lr=K.F1_LR)
    st = iv.state()
    assert torch.equal(st["A"], A.cpu()) and torch.equal(st["B"], B.cpu())


def test_non_finite_loss_refuses_the_run(setup):
    model, ex, gates, probe = setup
    bad = gates.copy()
    bad[:] = np.nan
    with pytest.raises(T.NonFiniteError):
        T.train_one(model, ex, bad, probe, family="F1", objective="probe", lam=3.0, seed=0,
                    steps=3)


def test_static_loss_scale_is_numerically_neutral_in_fp32(setup):
    model, ex, gates, probe = setup
    a, _ = T.train_one(model, ex, gates, probe, family="F2", objective="probe", lam=3.0,
                       seed=4, steps=STEPS, lr=3e-4)
    b, d = T.train_one(model, ex, gates, probe, family="F2", objective="probe", lam=3.0,
                       seed=4, steps=STEPS, lr=3e-4, loss_scale=1024.0)
    assert d["loss_scale"] == 1024.0
    assert torch.allclose(a.flat(), b.flat(), rtol=1e-4, atol=1e-6)


def test_diag_records_the_corpus_gate_mean(setup):
    model, ex, gates, probe = setup
    _, d = T.train_one(model, ex, gates, probe, family="F1", objective="probe", lam=3.0,
                       seed=0, steps=3)
    assert d["gate_mean_corpus"] == pytest.approx(float(np.mean(gates)))


def test_save_is_atomic(setup, tmp_path):
    from actreg2.families import save
    model, ex, gates, probe = setup
    iv, _ = T.train_one(model, ex, gates, probe, family="F1", objective="task", lam=0.0,
                        seed=0, steps=2)
    save(iv, str(tmp_path / "a.pt"), {})
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.pt"]


def test_loss_scale_rule_picks_the_smallest_adequate_scale():
    from actreg2.pilot import grad_agreement
    ref = torch.randn(1000)
    under = ref.clone()
    under[ref.abs() < 0.8] = 0.0                       # fp16 underflow of small entries
    r = grad_agreement({1.0: under, 1024.0: ref * 1.001, 16384.0: ref}, ref)
    assert r["chosen_loss_scale"] == 1024.0 and r["adequate"]
    assert r["rows"][0]["zero_frac_where_ref_nonzero"] > 0.3
    # forward-precision noise vs fp32 does not block the choice ...
    noisy32 = ref + 0.15 * torch.randn(1000)
    r = grad_agreement({1.0: under, 1024.0: ref * 1.001, 16384.0: ref}, noisy32)
    assert r["chosen_loss_scale"] == 1024.0 and r["adequate"]
    # ... but a largest scale that itself underflows is not adequate
    r = grad_agreement({1.0: under, 1024.0: under}, ref)
    assert not r["adequate"] and not r["top_scale_vs_fp32_ok"]


def test_grad_agreement_is_exact_for_tiny_gradients():
    # the real F2 L_align gradients are ~1e-8 per entry over millions of entries; fp32
    # F.cosine_similarity returned 1.0013 for such a vector against itself
    from actreg2.pilot import _agree
    g = torch.randn(3_000_000, generator=torch.Generator().manual_seed(0)) * 1e-9
    r = _agree(g, g)
    assert abs(r["cosine"] - 1.0) < 1e-9 and abs(r["norm_ratio"] - 1.0) < 1e-12
    assert -1.0 - 1e-12 <= _agree(g, torch.flip(g, [0]))["cosine"] <= 1.0 + 1e-12
