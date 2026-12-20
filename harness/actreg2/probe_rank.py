"""Rank every decoder layer of a model by how well a linear probe separates low- from
high-cohesion code at that layer's output (study s6, `runs_factors/DESIGN_s6.md`).

Data and probe are the paper-1 stage-0 protocol, unchanged
(`se_quality/paper_review/agent_systems/feasibility/stage0_read_controls.py`): the same 170-pair
Extract-Class corpus, the same 120-pair sample and 20% held-out split (seed 42), last-token
hidden state, standardized logistic regression, GroupKFold by pair. The only change is that
every hidden state 1..n_layers is probed instead of four. Hidden state h is the output of
decoder layer h - 1, so the ranking is over decoder layers 0..n_layers-1.

Ranking key (fixed before any fine-tuning): mean C0 AUC over R repeated group-shuffled 5-fold
splits, ties broken by the alpha-renamed (C2) AUC, then by the deeper layer. The plain
GroupKFold AUCs at paper 1's layers are written too, as a reproduction check.

    python -m actreg2.probe_rank --model qwen3b [--repeats 5]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time

import numpy as np

from . import config as K

CORPUS = r"<root>\se_quality\artifacts\ist2026\paperA_cohesion\corpus_real\corpus.parquet"
STAGE0 = r"<root>\se_quality\paper_review\agent_systems\feasibility"
STAGE0_JSON = {"qwen3b": "stage0_read_controls.json", "sc2_3b": "stage0_read_controls_sc2.json",
               "granite3b": "stage0_read_controls_granite.json",
               "qwen7b": "stage0_read_controls_q7b.json"}
MAX_TOK, N_PAIRS, N_FOLDS, HOLDOUT_FRAC, SEED = 1024, 120, 5, 0.20, 42
REPEATS = 5
_PYKW = set("""False None True and as assert async await break class continue def del elif
else except finally for from global if import in is lambda nonlocal not or pass raise return
try while with yield self print len range int str float list dict set tuple bool len enumerate
zip map filter sorted sum min max abs open super append range""".split())


def rank_dir() -> str:
    return os.path.join(os.environ.get("ACTREG2_OUT", os.path.join(K.REPO, "runs_factors")),
                        "probe_rank")


def alpha_rename(code: str) -> str:
    """Paper 1's C2 control, verbatim: identifiers -> v0, v1, ...; blank lines and trailing
    spaces removed."""
    names: dict = {}

    def repl(m):
        tok = m.group(0)
        if tok in _PYKW or tok.startswith("__"):
            return tok
        if tok not in names:
            names[tok] = "v%d" % len(names)
        return names[tok]
    renamed = re.sub(r"[A-Za-z_][A-Za-z_0-9]*", repl, code)
    return "\n".join(ln.rstrip() for ln in renamed.splitlines() if ln.strip() != "")


def sample_pairs():
    """The stage-0 sample and train split, by the same RNG calls in the same order."""
    import pandas as pd
    rng = np.random.RandomState(SEED)
    df = pd.read_parquet(CORPUS)
    if len(df) > N_PAIRS:
        df = df.iloc[sorted(rng.choice(len(df), N_PAIRS, replace=False))].reset_index(drop=True)
    hold = []
    for _, grp in df.groupby("complexity_label"):
        ids = grp["pair_id"].tolist()
        k = max(1, int(round(len(ids) * HOLDOUT_FRAC)))
        hold += list(rng.choice(ids, k, replace=False))
    hold = sorted(set(map(str, hold)))
    return df[~df["pair_id"].astype(str).isin(hold)].reset_index(drop=True), hold


def features(hf: str, texts: list, n_layers: int) -> np.ndarray:
    """[n_texts, n_layers + 1, d] last-token hidden states (index 0 = embeddings)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(hf)
    model = AutoModelForCausalLM.from_pretrained(hf, dtype=torch.float16, device_map="cuda")
    model.eval()
    out = []
    with torch.no_grad():
        for text in texts:
            enc = tok(text, return_tensors="pt", truncation=True, max_length=MAX_TOK).to("cuda")
            hs = model(**enc, output_hidden_states=True).hidden_states
            assert len(hs) == n_layers + 1, (len(hs), n_layers)
            out.append(np.stack([h[0, -1, :].float().cpu().numpy() for h in hs]))
    del model
    torch.cuda.empty_cache()
    return np.stack(out).astype(np.float32)


def cv_auc(X, y, groups, shuffle_seed: int | None = None) -> float:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if shuffle_seed is None:
        gkf = GroupKFold(n_splits=N_FOLDS)
    else:
        gkf = GroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=shuffle_seed)
    aucs = []
    for tr, te in gkf.split(X, y, groups):
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
        clf.fit(X[tr], y[tr])
        aucs.append(roc_auc_score(y[te], clf.predict_proba(X[te])[:, 1]))
    return float(np.mean(aucs))


def rank_layers(per_layer: dict) -> list:
    """Decoder layers, best first: mean C0 AUC, then mean C2 AUC, then the deeper layer."""
    return sorted(per_layer, key=lambda d: (-per_layer[d]["c0_auc"], -per_layer[d]["c2_auc"], -d))


def sweep(model: str, repeats: int = REPEATS) -> dict:
    from . import factors_jobs as J
    t0 = time.time()
    n_layers = J.N_LAYERS[model]
    train, hold = sample_pairs()
    texts, alpha, y, g = [], [], [], []
    for _, r in train.iterrows():
        for code, lab in ((str(r["before_code"]), 0), (str(r["after_code"]), 1)):
            texts.append(code)
            alpha.append(alpha_rename(code))
            y.append(lab)
            g.append(str(r["pair_id"]))
    y, g = np.array(y), np.array(g)
    F0 = features(J.model_hf(model), texts, n_layers)
    F2 = features(J.model_hf(model), alpha, n_layers)
    per_layer, plain = {}, {}
    for h in range(1, n_layers + 1):
        c0 = [cv_auc(F0[:, h], y, g, SEED + r) for r in range(repeats)]
        c2 = [cv_auc(F2[:, h], y, g, SEED + r) for r in range(repeats)]
        per_layer[h - 1] = {"hidden": h, "c0_auc": float(np.mean(c0)), "c0_sd": float(np.std(c0)),
                            "c2_auc": float(np.mean(c2)), "c0_reps": c0}
        plain[h] = cv_auc(F0[:, h], y, g)
    ranking = rank_layers(per_layer)
    reps = [sorted(per_layer, key=lambda d: (-per_layer[d]["c0_reps"][r], -d))
            for r in range(repeats)]
    np.savez_compressed(features_path(model), F0=F0, F2=F2, y=y, g=g)
    return {"model": model, "hf": J.model_hf(model), "n_layers": n_layers,
            "n_train_pairs": int(len(train)), "n_holdout_pairs": len(hold), "repeats": repeats,
            "per_layer": {str(d): v for d, v in per_layer.items()},
            "ranking": ranking, "ranking_per_repeat": reps,
            "ranking_c2": sorted(per_layer, key=lambda d: (-per_layer[d]["c2_auc"], -d)),
            "spearman_rank_vs_depth": spearman_depth(ranking),
            "auc_gain_by_layer": {str(d): per_layer[d]["c0_auc"] - (per_layer[d - 1]["c0_auc"]
                                                                   if d > 0 else 0.5)
                                  for d in per_layer},
            "plain_groupkfold_auc_by_hidden": {str(h): a for h, a in plain.items()},
            "stage0_check": stage0_check(model, plain), "runtime_sec": round(time.time() - t0, 1)}


def features_path(model: str) -> str:
    return os.path.join(rank_dir(), "%s_features.npz" % model)


def spearman_depth(ranking: list) -> float:
    """Spearman correlation of rank position (best = 0) with depth; -1 = 'deepest first'."""
    n = len(ranking)
    pos = np.arange(n, dtype=float)
    dep = np.array(ranking, dtype=float)
    return float(np.corrcoef(pos - pos.mean(), np.argsort(np.argsort(dep)) - (n - 1) / 2)[0, 1])


def stage0_check(model: str, plain: dict) -> dict:
    """Paper 1's C0 AUCs at its probed hidden states vs this sweep's plain GroupKFold AUCs."""
    p = os.path.join(STAGE0, STAGE0_JSON.get(model, ""))
    if model not in STAGE0_JSON or not os.path.isfile(p):
        return {}
    with open(p, encoding="utf-8") as f:
        old = json.load(f)["per_layer"]
    return {h: {"paper1": v["C0_real"]["auc"], "sweep": plain.get(int(h))} for h, v in old.items()}


def load_ranking(model: str) -> list:
    p = os.path.join(rank_dir(), "%s.json" % model)
    if not os.path.isfile(p):
        raise FileNotFoundError("no probe ranking for %s at %s; run "
                                "`python -m actreg2.probe_rank --model %s` first" % (model, p, model))
    with open(p, encoding="utf-8") as f:
        return [int(d) for d in json.load(f)["ranking"]]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--repeats", type=int, default=REPEATS)
    a = ap.parse_args(argv)
    os.makedirs(rank_dir(), exist_ok=True)
    out = os.path.join(rank_dir(), "%s.json" % a.model)
    if os.path.exists(out):
        raise SystemExit("REFUSING: %s exists; a ranking is written once" % out)
    res = sweep(a.model, a.repeats)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print("ranking", a.model, res["ranking"][:15], "check", res["stage0_check"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
