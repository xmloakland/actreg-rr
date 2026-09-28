import torch

from actreg2 import config as K
from actreg2.families import Intervention, LoRALinear, load, save


def _logits(model, ids):
    with torch.no_grad():
        return model(input_ids=ids).logits


def _ids(tok):
    return tok("class A:\n    def f(self):\n        return self.x\n", return_tensors="pt")["input_ids"]


def test_every_family_is_a_noop_at_init(model, tok, probe):
    ids = _ids(tok)
    base = _logits(model, ids)
    for fam in ("F1", "F2", "F3"):
        iv = Intervention(model, fam, probe.layer, seed=0)
        with iv.active():
            out = _logits(model, ids)
            assert iv.stash["h"].shape[-1] == model.config.hidden_size
        assert torch.allclose(out, base, atol=1e-6), fam


def test_detach_restores_the_exact_modules(model, tok, probe):
    before = {n: m for n, m in model.named_modules()}
    iv = Intervention(model, "F2", probe.layer, seed=0)
    with iv.active():
        assert any(isinstance(m, LoRALinear) for m in model.modules())
    after = {n: m for n, m in model.named_modules()}
    assert before.keys() == after.keys()
    assert all(before[n] is after[n] for n in before)
    assert not model.model.layers[probe.layer]._forward_hooks


def test_parameter_counts(model, probe):
    d, inter = model.config.hidden_size, model.config.intermediate_size
    kv = model.config.num_key_value_heads * (d // model.config.num_attention_heads)
    assert Intervention(model, "F1", probe.layer).n_params() == 2 * 8 * d
    assert Intervention(model, "F3", probe.layer).n_params() == 2 * 64 * d
    per_layer = 8 * ((d + d) * 2 + (d + kv) * 2 + (d + inter) * 3)
    assert Intervention(model, "F2", probe.layer).n_params() == per_layer * model.config.num_hidden_layers


def test_qwen3b_f2_parameter_count_matches_plan():
    # Qwen2.5-Coder-3B: d=2048, intermediate 11008, 36 layers, kv dim 256 (2 kv heads x 128)
    d, inter, kv, L = 2048, 11008, 256, 36
    per_layer = 8 * ((d + d) * 2 + (d + kv) * 2 + (d + inter) * 3)
    assert abs(per_layer * L - 1.5e7) / 1.5e7 < 0.01          # plan §3.2: about 1.5e7


def test_save_load_roundtrip(model, tok, probe, tmp_path):
    ids = _ids(tok)
    for fam in ("F1", "F2"):
        iv = Intervention(model, fam, probe.layer, seed=3)
        with torch.no_grad():
            for p in iv.parameters():
                p.add_(0.01 * torch.randn_like(p))
        with iv.active():
            want = _logits(model, ids)
        path = str(tmp_path / (fam + ".pt"))
        save(iv, path, {"x": 1})
        iv2 = load(model, path)
        with iv2.active():
            got = _logits(model, ids)
        assert torch.equal(want, got)
        assert iv2.meta == {"x": 1}


def test_stash_carries_gradient_to_every_family(model, tok, probe):
    ids = _ids(tok)
    for fam in ("F1", "F2"):
        iv = Intervention(model, fam, probe.layer, seed=0)
        for p in iv.parameters():
            p.requires_grad_(True)
        with iv.active():
            model(input_ids=ids)
            iv.stash["h"].sum().backward()
        grads = [p.grad for p in iv.parameters() if p.grad is not None]
        assert grads and any(g.abs().sum() > 0 for g in grads), fam
        assert all(not p.requires_grad for p in model.parameters())


def test_families_config_is_the_plan():
    assert K.FAMILIES["F1"] == {"kind": "residual", "rank": 8}
    assert K.FAMILIES["F3"]["rank"] == 64
    assert K.FAMILIES["F2"]["rank"] == 8 and K.FAMILIES["F2"]["alpha"] == 16.0
    assert len(K.FAMILIES["F2"]["targets"]) == 7
