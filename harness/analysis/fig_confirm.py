"""Figure of the confirmatory replication: test-task outcomes per model and condition.

Reads runs_confirm/CONFIRM_RESULTS.json (the per-run values behind Table
`tab:confirm-test`) and writes manuscript/figs/fig_confirm_test.pdf. CPU only.

    python analysis/fig_confirm.py [path/to/CONFIRM_RESULTS.json]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
DEFAULT = HERE.parent.parent / "runs_confirm" / "CONFIRM_RESULTS.json"
OUT = HERE.parent.parent / "paper" / "manuscript" / "figs" / "fig_confirm_test.pdf"

MODELS = [("qwen3b", "Qwen-3B"), ("sc2_3b", "StarCoder2-3B"),
          ("granite3b", "Granite-3B"), ("qwen7b", "Qwen-7B")]
# (key in the results file, label, colour, marker)
CONDITIONS = [
    ("edit_plain", "Small edit, plain", "0.45", "s"),
    ("edit_actreg", "Small edit, regularized", "#1b6ca8", "o"),
    ("edit_sham", "Small edit, sham", "#7fb3d5", "o"),
    ("lora_plain", "LoRA, plain", "#b9770e", "D"),
    ("lora_actreg", "LoRA, regularized", "#e5b25d", "D"),
]
OUTCOMES = [("neutral_pass", "T_neutral_pass", "Neutral pass rate on $T$"),
            ("directive_joint", "T_directive_joint", "Directive joint-win on $T$")]


def per_run(cell: dict, outcome: str) -> np.ndarray:
    """Per-seed values of one outcome for one test condition."""
    runs = cell["runs"][outcome]
    return np.array([runs[s] for s in sorted(runs)], dtype=float)


def draw(results: dict, out: Path) -> None:
    """Draw the two-row, four-column figure."""
    rng = np.random.default_rng(0)  # jitter only; no result depends on it
    fig, axes = plt.subplots(2, 4, figsize=(9.6, 4.6), sharey="row")
    for col, (key, name) in enumerate(MODELS):
        model = results["models"][key]
        for row, (run_key, base_key, ylabel) in enumerate(OUTCOMES):
            ax = axes[row, col]
            base = model["selected"]["base"][base_key]
            ax.axhline(base, color="black", lw=0.9, ls="--", zorder=1)
            for x, (cond, _label, colour, marker) in enumerate(CONDITIONS):
                values = per_run(model["test"][cond], run_key)
                jitter = rng.uniform(-0.16, 0.16, size=values.size)
                ax.scatter(x + jitter, values, s=7, color=colour, alpha=0.45,
                           linewidths=0, zorder=2)
                ax.scatter([x], [values.mean()], s=46, color=colour, marker=marker,
                           edgecolors="black", linewidths=0.7, zorder=3)
            ax.set_xlim(-0.6, len(CONDITIONS) - 0.4)
            ax.set_ylim(-0.03, 1.03)
            ax.set_xticks([])
            ax.grid(axis="y", lw=0.3, color="0.85")
            ax.set_axisbelow(True)
            if row == 0:
                ax.set_title(name, fontsize=9)
            if col == 0:
                ax.set_ylabel(ylabel, fontsize=8)
            ax.tick_params(labelsize=7)
    handles = [plt.Line2D([], [], marker=m, color=c, ls="", markeredgecolor="black",
                          markeredgewidth=0.7, markersize=6, label=lab)
               for _k, lab, c, m in CONDITIONS]
    handles.append(plt.Line2D([], [], color="black", lw=0.9, ls="--",
                              label="Base model / prompt alone"))
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=7.5, frameon=False,
               handletextpad=0.3, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    draw(json.loads(src.read_text(encoding="utf-8")), OUT)
