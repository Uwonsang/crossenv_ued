"""Combine fixed-task and PCG ablation bars for one batch size."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SUMMARY = (
    Path(__file__).parent
    / "results"
    / "ablation_xp"
    / "ablation_xp_summary.csv"
)
DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "output"
    / "pdf"
    / "ablation_xp_bar_16K_combined.pdf"
)

# Keep the method order and colors from ablation_xp_graph.py.
METHODS = [
    ("CEC", "CEC", "#117733"),
    ("+ Decoupled", "+ Decoup.", "#009E73"),
    ("+ Adv.", "+ Adv.", "#CC79A7"),
    ("DCEC", "+ Inv.\n(DCEC)", "#0072B2"),
]

PLOT_RC = {
    "font.family": "DejaVu Sans",
    "font.size": 44,
    "axes.titlesize": 48,
    "axes.labelsize": 44,
    "xtick.labelsize": 36,
    "ytick.labelsize": 40,
}

EVALUATIONS = [
    ("fixed_5_tasks", "(a) 5 Fixed Tasks"),
    ("pcg_100_tasks", "(b) 100 Procedurally\nGenerated Tasks"),
]


def _load_panel(
    summary: pd.DataFrame,
    evaluation: str,
    batch: str,
) -> pd.DataFrame:
    method_order = [method for method, _, _ in METHODS]
    panel = summary.loc[
        (summary["eval"] == evaluation) & (summary["batch"] == batch)
    ].set_index("method").reindex(method_order)
    if panel[["mean", "sem"]].isna().any().any():
        missing = panel.index[panel[["mean", "sem"]].isna().any(axis=1)]
        raise ValueError(
            f"Missing {evaluation}/{batch} values for: {missing.tolist()}"
        )
    return panel


def _plot_panel(
    ax: plt.Axes,
    panel: pd.DataFrame,
    title: str,
) -> None:
    x = np.arange(len(METHODS))
    ax.bar(
        x,
        panel["mean"].to_numpy(dtype=float),
        width=0.7,
        yerr=panel["sem"].to_numpy(dtype=float),
        capsize=5,
        color=[color for _, _, color in METHODS],
        edgecolor="none",
        linewidth=0,
        alpha=0.8,
        ecolor="black",
        error_kw={"elinewidth": 1.5, "capthick": 1.5},
    )
    ax.set_xticks(x)
    ax.set_xticklabels(
        [display for _, display, _ in METHODS],
        ha="center",
        multialignment="center",
    )
    ax.tick_params(axis="x", pad=10)
    ax.set_xlabel("Algorithm", labelpad=12)
    ax.set_title(title, fontweight="normal", pad=20)
    ax.grid(False)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(True)


def plot_combined(
    summary: pd.DataFrame,
    batch: str,
    output_path: Path,
) -> None:
    with plt.rc_context(PLOT_RC):
        fig, axes = plt.subplots(
            1,
            2,
            figsize=(24.0, 8.0),
            sharey=True,
        )
        for ax, (evaluation, title) in zip(axes, EVALUATIONS):
            panel = _load_panel(summary, evaluation, batch)
            _plot_panel(ax, panel, title)

        axes[0].set_ylabel("XP Reward", labelpad=12)
        axes[0].set_ylim(0, 350)
        axes[0].set_yticks([0, 100, 200, 300])
        axes[1].tick_params(axis="y", labelleft=False)

        fig.tight_layout(pad=0.6, w_pad=0.8)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path)
        plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary",
        type=Path,
        default=DEFAULT_SUMMARY,
    )
    parser.add_argument("--batch", default="16K")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = pd.read_csv(args.summary)
    required = {"method", "batch", "mean", "sem", "eval"}
    missing = required - set(summary.columns)
    if missing:
        raise ValueError(
            f"Missing columns in {args.summary}: {sorted(missing)}"
        )
    plot_combined(summary, args.batch, args.output)
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
