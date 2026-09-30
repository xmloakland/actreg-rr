"""Frozen protocol constants for paper 2 (Stage-1 registered report).

Every number here is either (a) fixed by `stage1/PAPER2_PLAN.md`, or (b) inherited verbatim
from paper 1's harness (`xmloakland/actreg`, `code/p3_exp` and `code/confirmatory`) and
marked INHERITED. Nothing in the run scripts may override a constant in this file; they
read it from here. Paths are relative to the repository so the same checkout runs on the
Windows workstation and on CI.
"""
from __future__ import annotations

import os

HERE = os.path.dirname(os.path.abspath(__file__))
HARNESS = os.path.dirname(HERE)
REPO = os.path.dirname(HARNESS)
ASSETS = os.path.join(HARNESS, "assets")
# Where adapters, caches and ledgers go. Override with ACTREG2_OUT (e.g. a fast local SSD).
OUT = os.environ.get("ACTREG2_OUT", os.path.join(REPO, "runs"))

BENCH_JSON = os.path.join(ASSETS, "exec_bench_v3_tasks.json")
TRAIN_CORPUS = os.path.join(ASSETS, "train_corpus_bp.json")
DEV_CORPUS = os.path.join(ASSETS, "dev_corpus_bp.json")
PROBES = os.path.join(ASSETS, "probes")

# ---------------------------------------------------------------------------------------
# Models (plan §3.1, §5). l* is read from each frozen probe, never chosen here.
# ---------------------------------------------------------------------------------------
MODELS = {
    "qwen3b": {"hf": "Qwen/Qwen2.5-Coder-3B-Instruct", "bs": 12},
    "qwen7b": {"hf": "Qwen/Qwen2.5-Coder-7B-Instruct", "bs": 6},
    "sc2_3b": {"hf": "bigcode/starcoder2-3b", "bs": 12},
    "granite3b": {"hf": "ibm-granite/granite-3b-code-instruct-2k", "bs": 12},
}
PRIMARY_MODEL = "qwen3b"

# ---------------------------------------------------------------------------------------
# INHERITED from paper 1 (p3_exp/common.py, p3_exp/train.py, confirmatory/run_confirmatory.py)
# ---------------------------------------------------------------------------------------
KAPPA = 10.0            # gate sharpness, g = sigmoid(KAPPA * (tau - s))
TRAIN_STEPS = 200
MAX_TOK = 1024          # tokenizer truncation
GEN_EXEC = 448          # max_new_tokens on the executable bench
GEN_DEV = 512           # max_new_tokens on the dev split (paper 1 GEN_CORPUS)
F1_LAMBDA = 3.0         # paper 1's published lambda (sham matched)
F1_LR = 1e-3
DTYPE = "float16"       # base-model dtype used for every paper-1 number
MAX_TOK_INCONTEXT = 4096  # the in-context control's prompts exceed MAX_TOK; never truncate
# Paper 1's own gate positive control (gate_sweep.py): the frozen tau gives this mean gate
# on the training corpus with the qwen3b probe. Checked at startup for qwen3b.
PAPER1_TAU, PAPER1_GBAR, PAPER1_GBAR_TOL = 2.7314045429, 0.18757, 5e-3
SCORE_RECHECK_N, SCORE_RECHECK_TOL = 3, 1e-3   # cached base scores re-verified at startup
N_CAP = 96                                      # freeze refuses a larger n per cell
# pilot f2grad: F2 L_align gradients in fp16 vs an fp32 reference, smallest adequate scale
LOSS_SCALES = [1.0, 1024.0, 16384.0]
# decision: agreement with the fp16 gradient at the LARGEST scale (isolates underflow from
# forward-precision differences); fp32 agreement is reported descriptively
GRAD_COS_MIN, GRAD_RATIO_BAND = 0.999, (0.99, 1.01)
GRAD_TOP_VS_FP32_COS_MIN = 0.95    # coarse anchor: the largest scale must not itself underflow
# pilot decode: regenerated base cells must reproduce paper 1's archived extractions
DECODE_MIN_MATCH = 64                           # of 66 tasks, per prompt
PROMPT_TRAIN = ("# Refactor the following Python to reduce class coupling.\n{code}\n"
                "# Refactored version:\n")

# ---------------------------------------------------------------------------------------
# Paper 2 design (plan §3–§4)
# ---------------------------------------------------------------------------------------
GATE_TARGETS = {"sel": 0.19, "sat": 0.93}     # selective / saturated gate rates
GATE_TOL = 0.01                               # outcome-neutral check 3
F2_LAMBDA_GRID = [0.3, 1.0, 3.0, 10.0]
F2_LR_GRID = [1e-4, 3e-4, 1e-3]
RQ3_LAMBDA_GRID = [0.3, 1.0, 3.0, 10.0]       # per-model lambda on dev at the selective rate

FAMILIES = {
    # paper 1's family: residual edit h' = h + B A h at l*, rank 8
    "F1": {"kind": "residual", "rank": 8},
    # standard LoRA, all attention + MLP projections, all layers
    "F2": {"kind": "lora", "rank": 8, "alpha": 16.0,
           "targets": ["q_proj", "k_proj", "v_proj", "o_proj",
                       "gate_proj", "up_proj", "down_proj"]},
    # the advisor's "different rank": residual edit at rank 64 (exploratory)
    "F3": {"kind": "residual", "rank": 64},
}
OBJECTIVES = ("task", "probe", "sham")

# Seed ranges are disjoint by construction (plan §8): pilot seeds never enter the
# confirmatory sample.
SEEDS = {
    "pilot": list(range(50, 56)),          # SD re-estimate, 6 seeds
    "pilot_f2": list(range(60, 63)),       # F2 feasibility, 3 seeds
    "calib": [0],                          # dev-split calibration (paper 1 used seed 0)
    "confirm": list(range(100, 148)),      # start only; n comes from frozen/design.json (60)
    "explore": list(range(100, 112)),      # F3 and full-FT exploratory, 12 runs
    "rq3": list(range(100, 124)),          # RQ3, 24 runs
}

# Holm family and SESOIs (plan §4, §6). Frozen at Stage 1.
ALPHA = 0.05
SESOI = {"H1": 0.20, "H2": 0.25, "H3": 0.10, "H4": 0.20, "H5": 0.10}
POSITIVE_CONTROL_ALPHA = 0.05              # one-sided, F1 anchor replication
COLLAPSE_MARGIN = 0.15                      # outcome-neutral check 2
PRESERVE_MARGIN = 0.20                      # secondary preservation-rate outcome

# In-context data control (plan §3.3): number of training pairs shown in the prompt and
# the fixed seed that picks them.
INCONTEXT_K = 3
INCONTEXT_SEED = 20260928


def model_out(model_key: str) -> str:
    p = os.path.join(OUT, model_key)
    os.makedirs(p, exist_ok=True)
    return p
