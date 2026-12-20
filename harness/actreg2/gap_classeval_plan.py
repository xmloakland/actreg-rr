"""G1 plan: the units of the ClassEval confirmatory design, the adapter registry and the guards.

Units (DESIGN.md, runs_gap/classeval): one cell = one arm (base model or one stored adapter) of one
model under one prompt, over every task of a split. Paper K: every setting any of the seven
out-of-sample criteria picked in any of the 16 groups (harness/analysis/rule_compare.json,
confirm_oos), with its three selection-stage adapters (seeds 400-402) in the confirm tree.
Paper C: the corpus-test adapters (orig and public-first, seeds 600-605, four models). The
adapters are read only: sha256 against the sidecar, trained under the frozen design.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from dataclasses import dataclass, field

# any harness write through config.OUT lands in this study's tree, never in a stored run tree
os.environ.setdefault("ACTREG2_OUT", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "runs_gap", "classeval"))

from . import classeval_build as CB  # noqa: E402
from . import codeutil as U  # noqa: E402
from . import config as K  # noqa: E402

DESIGN_TAG = "classeval-confirm-design-v1"
OUT_ROOT = os.path.join(K.REPO, "runs_gap", "classeval")
REC_ROOT = os.environ.get("GAP_CLASSEVAL_REC", "<root>/actreg_gap/classeval")
FROZEN_FILES = ("runs_gap/classeval/DESIGN.md", "harness/actreg2/gap_classeval_plan.py",
                "harness/actreg2/gap_classeval_stats.py", "harness/actreg2/gap_classeval_sens.py",
                "harness/actreg2/gap_classeval_confirm.py", "harness/actreg2/gap_classeval_report.py")
RULE_JSON = os.path.join(K.HARNESS, "analysis", "rule_compare.json")
RULE_JSON_SHA256 = "b2e016c062bc7e1de1381d6b47c238e91e17c206c65df624db7dfe3aaf500851"   # at 41f9a3f
K_TREE = r"<root>/actreg_rr_locus/runs_confirm"
C_TREE = r"<root>/actreg3/runs/corpus_test"
ACTREG3_SRC = r"<root>/actreg3/src"
FORBIDDEN_WRITE = tuple(os.path.join(K.REPO, d) for d in (
    "runs", "runs_confirm", "runs_confirm2", "runs_s1b", "runs_next", "runs_factors")) + (
    "<root>/actreg_rr_locus", "<root>/actreg3/runs")
MODELS = ("qwen3b", "sc2_3b", "granite3b", "qwen7b")
PROMPTS = ("neutral", "directive")
K_RULES = ("R-proposed", "R-rewrite", "R-safety", "R-usefulness", "R-lowlr", "R-lowlr-safe", "R-loss")
TIER_A_RULES = ("R-proposed", "R-lowlr-safe")
C_CORPORA, C_SEEDS = ("orig", "facade"), tuple(range(600, 606))
N_K_SETTINGS, N_K_ADAPTERS, N_C_ADAPTERS = 40, 120, 48
GEN = CB.GEN_CLASSEVAL
SCOPE_BASE = (("qwen3b", "neutral"),)
SCOPE_C_MODELS = ("qwen3b",)
SCOPE_K_MODELS = ("qwen3b",)
GEN_BS: dict = {}            # generation batch size per model (DESIGN.md); default the harness's


# =========================================================================== units
@dataclass
class Unit:
    """One cell: an arm (base or one adapter) of one model under one prompt."""
    phase: int
    paper: str                      # "base", "C" or "K"
    model: str
    arm: str                        # "base" or the adapter key (file stem)
    prompt: str
    adapter: str | None = None      # .pt path, read only
    family: str = "base"            # base, F1, F1x3 (three edits) or F2 (LoRA)
    info: dict = field(default_factory=dict)

    @property
    def key(self) -> str:
        return "%s__%s__%s" % (self.model, self.arm, self.prompt)


def family_of(stem: str) -> str:
    loc = stem.split("__")[2]
    if loc.startswith("F2"):
        return "F2"
    return "F1x3" if loc.count(".") >= 1 else "F1"


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def k_settings(rule_json: str = RULE_JSON) -> list[dict]:
    """Every (model, stem) any OOS criterion picked in any of the 16 groups, with its stored
    selection-stage adapters (seeds 400-402) and the (group, rule) pairs that picked it."""
    if sha256_file(rule_json) != RULE_JSON_SHA256:
        raise SystemExit("REFUSING: %s differs from the frozen sha256" % rule_json)
    with open(rule_json, encoding="utf-8") as f:
        oos = json.load(f)["confirm_oos"]
    out: dict = {}
    for m in MODELS:
        for a, g in sorted(oos["models"][m]["groups"].items()):
            if not all(_under(p, K_TREE) for r in K_RULES for p in (g["rules"][r] or {}).get("adapters") or []):
                raise SystemExit("REFUSING: %s / %s has an adapter outside %s" % (m, a, K_TREE))
            for r in K_RULES:
                p = g["rules"].get(r)
                if not p or not p.get("stem"):
                    raise SystemExit("REFUSING: %s / %s has no %s pick" % (m, a, r))
                s = out.setdefault((m, p["stem"]), {"model": m, "stem": p["stem"], "lr": p["lr"],
                                                    "lam": p["lam"], "adapters": sorted(p["adapters"]),
                                                    "picked_by": []})
                s["picked_by"].append("%s / %s" % (a, r))
    for s in out.values():
        s["tier"] = "A" if any(pb.split(" / ")[1] in TIER_A_RULES for pb in s["picked_by"]) else "B"
    return [out[k] for k in sorted(out)]


def c_adapters() -> list[dict]:
    """Paper C's corpus-test adapters: 4 models x {orig, facade} x seeds 600-605 (paired by seed)."""
    sys.path.insert(0, ACTREG3_SRC) if ACTREG3_SRC not in sys.path else None
    from actreg3.corpus_test import key_of          # imported, not copied (key format)
    from .modeling import Probe
    out = []
    for m in MODELS:
        layer = Probe(m).layer
        for seed in C_SEEDS:
            for corpus in C_CORPORA:
                key = key_of(m, corpus, layer, seed)
                out.append({"model": m, "key": key, "corpus": corpus, "seed": seed,
                            "pt": os.path.join(C_TREE, m, "adapters", key + ".pt")})
    return out


def plan(rule_json: str = RULE_JSON) -> list[Unit]:
    """All units of the study in run order (phase, then model, then prompt, then arm)."""
    ks, cs = k_settings(rule_json), c_adapters()
    n_ad = sum(len(s["adapters"]) for s in ks)
    if (len(ks), n_ad, len(cs)) != (N_K_SETTINGS, N_K_ADAPTERS, N_C_ADAPTERS):
        raise SystemExit("REFUSING: plan has %d K settings, %d K adapters, %d C adapters; the design "
                         "fixes %d, %d, %d" % (len(ks), n_ad, len(cs), N_K_SETTINGS, N_K_ADAPTERS,
                                               N_C_ADAPTERS))
    missing = [p for p in [a for s in ks for a in s["adapters"]] + [c["pt"] for c in cs]
               if not (os.path.exists(p) and os.path.exists(p[:-3] + ".json"))]
    if missing:
        raise SystemExit("REFUSING: %d stored adapters or sidecars missing, e.g. %s" % (len(missing), missing[0]))
    units = [Unit(1, "base", m, "base", p) for m in MODELS for p in PROMPTS]
    units += [Unit(2, "C", c["model"], c["key"], "neutral", c["pt"], "F1",
                   {"corpus": c["corpus"], "seed": c["seed"]}) for m in MODELS for c in cs
              if c["model"] == m]
    for phase, tier in ((3, "A"), (4, "B")):
        for m in MODELS:
            for p in PROMPTS:
                for s in ks:
                    if s["model"] != m or s["tier"] != tier:
                        continue
                    for pt in s["adapters"]:
                        arm = os.path.basename(pt)[:-3]
                        units.append(Unit(phase, "K", m, arm, p, pt, family_of(s["stem"]),
                                          {"stem": s["stem"], "seed": int(arm.rsplit("__s", 1)[1]),
                                           "tier": tier, "picked_by": s["picked_by"]}))
    return units


def k_differing(rule_json: str = RULE_JSON) -> dict:
    """group name -> (model, lowest-safe-lr stem, joint-win objective stem) for the groups where
    the two picks differ; in every other group the two picks are the same adapters, so their
    paired difference is exactly zero without scoring (greedy decoding, same batches)."""
    with open(rule_json, encoding="utf-8") as f:
        oos = json.load(f)["confirm_oos"]
    out = {}
    for m in MODELS:
        for a, g in sorted(oos["models"][m]["groups"].items()):
            ls, pr = g["rules"]["R-lowlr-safe"]["stem"], g["rules"]["R-proposed"]["stem"]
            if ls != pr:
                out["%s / %s" % (m, a)] = (m, ls, pr)
    return out


def scoped(units: list[Unit], scope: str = "trimmed") -> list[Unit]:
    """The trimmed scope of DESIGN.md (GPU budget): base models in SCOPE_BASE; Paper C on
    SCOPE_C_MODELS, all six seed pairs; Paper K the two picks of every differing group of the
    SCOPE_K_MODELS (K-G1), all three seeds; neutral prompt only. 'full' keeps every unit."""
    if scope == "full":
        return units
    kd = {(m, s) for m, ls, pr in k_differing().values() for s in (ls, pr)}
    keep = []
    for u in units:
        if u.paper == "base":
            ok = (u.model, u.prompt) in SCOPE_BASE
        elif u.paper == "C":
            ok = u.model in SCOPE_C_MODELS
        else:
            ok = u.prompt == "neutral" and u.model in SCOPE_K_MODELS and (u.model, u.info["stem"]) in kd
        if ok:
            keep.append(u)
    return keep


def timing_subset(units: list[Unit]) -> list[Unit]:
    """Dry-run subset per model: base x 2 prompts, one tier-A one-edit adapter x 2 prompts, one
    tier-A LoRA adapter (neutral), one C orig adapter (neutral); seed 400 / 600."""
    out = []
    for m in MODELS:
        mu = [u for u in units if u.model == m]
        out += [u for u in mu if u.paper == "base"]
        for fam, prompts in (("F1", PROMPTS), ("F2", ("neutral",))):
            arm = next(u.arm for u in mu if u.paper == "K" and u.family == fam
                       and u.info["tier"] == "A" and u.info["seed"] == 400)
            out += [u for u in mu if u.arm == arm and u.prompt in prompts]
        out += [next(u for u in mu if u.paper == "C" and u.info["corpus"] == "orig"
                     and u.info["seed"] == 600)]
    return out


# =========================================================================== guards
def _under(path: str, root: str) -> bool:
    p, r = os.path.normcase(os.path.abspath(path)), os.path.normcase(os.path.abspath(root))
    try:
        return os.path.commonpath([p, r]) == r
    except ValueError:                                   # different drives
        return False


def check_write(path: str) -> str:
    """Refuses any output path inside a stored run tree."""
    if any(_under(path, f) for f in FORBIDDEN_WRITE):
        raise SystemExit("REFUSING: %s is inside a stored run tree" % path)
    return path


def git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", K.REPO, *args], capture_output=True, text=True, timeout=30)


def check_heldout_allowed() -> str:
    """The held-out split needs the design tag, with the frozen files unchanged since it."""
    tag = git("rev-parse", "--verify", DESIGN_TAG + "^{commit}")
    if tag.returncode != 0:
        raise SystemExit("REFUSING: tag %s does not exist; freeze the design first" % DESIGN_TAG)
    for f in FROZEN_FILES:
        if git("cat-file", "-e", "%s:%s" % (DESIGN_TAG, f)).returncode != 0:
            raise SystemExit("REFUSING: %s is not in tag %s" % (f, DESIGN_TAG))
    if git("diff", "--quiet", DESIGN_TAG, "--", *FROZEN_FILES).returncode != 0:
        raise SystemExit("REFUSING: frozen files differ from tag %s" % DESIGN_TAG)
    return tag.stdout.strip()


def load_tasks(split: str) -> list[dict]:
    """The split's tasks, hash-checked by the loader, with LCOM4 before and the manifest flags."""
    tasks, man = CB.load_split(split)
    held = {r["id"] for r in man["tasks"] if r["split"] == "heldout"}
    if not tasks or (split == "smoke" and any(t["id"] in held for t in tasks)):
        raise SystemExit("REFUSING: %s split is empty or mixes held-out tasks" % split)
    flags = {r["id"]: r for r in man["tasks"]}
    return [{**t, "prim_before": U.lcom4(t["source"]), "mean_before": U.lcom4_mean(t["source"]),
             "size_matched": bool(flags[t["id"]].get("size_matched"))} for t in tasks]


def open_adapter(model, unit: Unit, frozen_sha: str):
    """Load one stored adapter READ ONLY after checking it against its sidecar."""
    import torch
    from . import store as S
    side = unit.adapter[:-3] + ".json"
    sc = S.read_json(side)
    sha = sha256_file(unit.adapter)
    if sha != sc.get("pt_sha256"):
        raise SystemExit("REFUSING: %s differs from its sidecar sha256" % unit.adapter)
    if sc.get("frozen_sha") != frozen_sha:
        raise SystemExit("REFUSING: %s was trained under another frozen design" % unit.adapter)
    d = torch.load(unit.adapter, map_location="cpu", weights_only=False)
    if d.get("nextexp"):
        from .nextexp import load_iv
        iv = load_iv(model, unit.adapter)
    else:
        from .families import load
        iv = load(model, unit.adapter)
    return iv, sha
