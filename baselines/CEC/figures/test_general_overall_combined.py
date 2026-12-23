"""Combine fixed-task and PCG overall XP bar plots into one PDF."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_FIXED_TABLE = (
    PROJECT_ROOT
    / "artifacts"
    / "test_general_graph_ICRL_xp_fcp_fixed_check"
    / "test_general_xp_overall_table.csv"
)
DEFAULT_PCG_TABLE = (
    PROJECT_ROOT
    / "artifacts"
    / "test_general_graph_pcg_ICRL"
    / "test_general_pcg_xp_overall_table.csv"
)
DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "output"
    / "pdf"
    / "test_general_xp_pcg_overall_combined.pdf"
)

ALGORITHM_ORDER = [
    "IPPO",
    "E3T",
    "FCP",
    "CEC_envs64",
    "CEC_IDAAC_envs32",
    "CEC_IDAAC_envs256",
]

ALGORITHM_LABELS = {
    "IPPO": "IPPO",
    "E3T": "E3T",
    "FCP": "FCP",
    "CEC_envs64": "CEC",
    "CEC_IDAAC_envs32": "DCEC (8K)",
    "CEC_IDAAC_envs256": "DCEC (65K)",
}

# Keep the colors used by the two original overall plots.
ALGORITHM_COLORS = {
    "IPPO": "#d62728",
    "E3T": "#7b126b",
    "FCP": "#e3a21a",
    "CEC_envs64": "#117733",
    "CEC_IDAAC_envs32": "#56B4E9",
    "CEC_IDAAC_envs256": "#0072B2",
}

PLOT_RC = {
    "font.family": "DejaVu Sans",
    "font.size": 44,
    "axes.titlesize": 48,
    "axes.labelsize": 44,
    "xtick.labelsize": 40,
    "ytick.labelsize": 40,
}


def _load_summary(
    path: Path,
    mean_column: str,
    error_column: str,
) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {"algorithm", mean_column, error_column}
    missing_columns = required - set(frame.columns)
    if missing_columns:
        raise ValueError(
            f"Missing columns in {path}: {sorted(missing_columns)}"
        )

    indexed = frame.set_index("algorithm").reindex(ALGORITHM_ORDER)
    if indexed[[mean_column, error_column]].isna().any().any():
        missing_algorithms = indexed.index[
            indexed[[mean_column, error_column]].isna().any(axis=1)
        ].tolist()
        raise ValueError(
            f"Missing algorithm values in {path}: {missing_algorithms}"
        )

    return pd.DataFrame(
        {
            "mean": indexed[mean_column].astype(float),
            "sem": indexed[error_column].astype(float),
        },
        index=indexed.index,
    )


def _display_labels() -> list[str]:
    return [
        ALGORITHM_LABELS[algorithm].replace(" ", "\n", 1)
        if ALGORITHM_LABELS[algorithm].startswith("DCEC ")
        else ALGORITHM_LABELS[algorithm]
        for algorithm in ALGORITHM_ORDER
    ]


def _plot_panel(
    ax: plt.Axes,
    summary: pd.DataFrame,
    title: str,
) -> None:
    x = np.arange(len(ALGORITHM_ORDER))
    ax.bar(
        x,
        summary["mean"].to_numpy(),
        width=0.7,
        yerr=summary["sem"].to_numpy(),
        color=[ALGORITHM_COLORS[a] for a in ALGORITHM_ORDER],
        edgecolor="none",
        linewidth=0,
        alpha=0.8,
        ecolor="black",
        capsize=5,
        error_kw={"elinewidth": 1.5, "capthick": 1.5},
    )
    ax.set_xticks(x)
    ax.set_xticklabels(_display_labels(), ha="center")
    ax.tick_params(axis="x", pad=10)
    ax.set_xlabel("Algorithm", labelpad=12)
    ax.set_title(title, fontweight="normal", pad=20)
    ax.grid(False)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(True)


def plot_combined(
    fixed: pd.DataFrame,
    pcg: pd.DataFrame,
    output_path: Path,
) -> None:
    with plt.rc_context(PLOT_RC):
        fig, axes = plt.subplots(
            1,
            2,
            figsize=(24.0, 8.0),
            sharey=True,
        )
        _plot_panel(axes[0], fixed, "(a) 5 Fixed Tasks")
        _plot_panel(
            axes[1],
            pcg,
            "(b) 100 Procedurally\nGenerated Tasks",
        )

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
        "--fixed-table",
        type=Path,
        default=DEFAULT_FIXED_TABLE,
    )
    parser.add_argument(
        "--pcg-table",
        type=Path,
        default=DEFAULT_PCG_TABLE,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    fixed = _load_summary(
        args.fixed_table,
        mean_column="mean_over_maps",
        error_column="sem_seeds",
    )
    pcg = _load_summary(
        args.pcg_table,
        mean_column="mean_reward",
        error_column="sem_pair_units",
    )
    plot_combined(fixed, pcg, args.output)
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
