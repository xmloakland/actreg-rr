"""Offline fixtures: a tiny Qwen2-architecture model and a BPE tokenizer trained on the
training corpus. No network, no GPU. The model has the same module names as
Qwen2.5-Coder (q/k/v/o/gate/up/down_proj), so every family and hook path is exercised."""
import json
import os
import sys

import numpy as np
import pytest
import torch

HARNESS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HARNESS)

from actreg2 import config as K  # noqa: E402

D_MODEL, N_LAYERS, L_STAR = 64, 4, 3        # hidden_states index 3 == output of layer 2


@pytest.fixture(scope="session")
def rows():
    with open(K.TRAIN_CORPUS, encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="session")
def tok(rows):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast
    t = Tokenizer(models.BPE())
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=600, special_tokens=["<pad>", "<eos>"],
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    t.train_from_iterator([r["before_code"] + r["after_code"] for r in rows], tr)
    fast = PreTrainedTokenizerFast(tokenizer_object=t, pad_token="<pad>", eos_token="<eos>")
    return fast


def _make_model(tok):
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(1234)
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=D_MODEL, intermediate_size=128,
                      num_hidden_layers=N_LAYERS, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=2048,
                      pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
                      tie_word_embeddings=False)
    m = Qwen2ForCausalLM(cfg).float()
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    from actreg2.modeling import pin_decoding
    pin_decoding(m, tok)
    return m


@pytest.fixture()
def model(tok):
    return _make_model(tok)


@pytest.fixture(scope="session")
def probe_npz(tmp_path_factory):
    rng = np.random.RandomState(7)
    p = tmp_path_factory.mktemp("probe") / "tiny.npz"
    w = rng.randn(D_MODEL).astype(np.float32)
    np.savez(p, w=w / np.linalg.norm(w), b=np.float32(0.1),
             scaler_mean=np.zeros(D_MODEL, np.float32),
             scaler_scale=np.ones(D_MODEL, np.float32) * 0.5,
             l_star=np.int64(L_STAR), youden_tau=np.float32(0.0))
    return str(p)


@pytest.fixture()
def probe(probe_npz):
    from actreg2.modeling import Probe
    return Probe(npz=probe_npz)

# s6 reads a probe ranking per model; tests get a fixed fake one (never the real sweep).
FAKE_RANKS = {"qwen3b": [25, 24, 26, 23, 27, 22, 28, 21, 29, 20, 30, 19, 31, 18, 32, 17],
              "sc2_3b": [25, 26, 24, 27, 23, 28, 22, 29, 21, 20, 19, 18, 17, 16, 15, 14]}


@pytest.fixture(autouse=True)
def fake_probe_ranks(tmp_path_factory, monkeypatch):
    from actreg2 import probe_rank as PR
    d = tmp_path_factory.mktemp("probe_rank")
    for m, r in FAKE_RANKS.items():
        (d / ("%s.json" % m)).write_text(json.dumps({"ranking": r}), encoding="utf-8")
    monkeypatch.setattr(PR, "rank_dir", lambda: str(d))
    return d
