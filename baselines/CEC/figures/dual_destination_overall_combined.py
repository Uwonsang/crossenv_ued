"""Combine fixed-task and procedural Dual Destination XP bars into one PDF.

Shares its fonts and 3:1 size with test_general_overall_combined.py.
Input: the six {model_group}_numenv256_pairs.csv files written by
random3_procedural_xp_eval.py (commit 3454bea), training seeds 0-5.
"""

import argparse
from pathlib import Path

import pandas as pd

from test_general_overall_combined import PLOT_RC, PROJECT_ROOT, plt

GROUPS = {
    "IPPO": ["ippo_empty", "ippo_wall_a"],
    "E3T": ["e3t_empty", "e3t_wall_a"],
    "CEC": ["cec_random3"],
    "DCEC": ["dcec_random3"],
}
COLORS = ["#D62728", "#7B126B", "#117733", "#56B4E9"]
PANELS = [
    ("fixed", "(a) 2 Fixed Tasks"),
    ("procedural", "(b) 100 Procedurally\nGenerated Tasks"),
]


def load_statistics(results_dir):
    """Mean and SEM over seed pairs; IPPO/E3T are first averaged over their two training maps."""
    stats = {}
    for algorithm, groups in GROUPS.items():
        frame = pd.concat(
            pd.read_csv(results_dir / f"{group}_numenv256_pairs.csv") for group in groups
        )
        reward = frame.groupby(["split", "seed_pair"])["reward_mean"].mean()
        normalized = (reward + 100) / 300
        stats[algorithm] = normalized.groupby("split").agg(["mean", "sem"])
    return pd.concat(stats, names=["algorithm"]).swaplevel()


def plot_combined(stats, output_path):
    with plt.rc_context(PLOT_RC):
        fig, axes = plt.subplots(1, 2, figsize=(24, 8), sharey=True)
        for ax, (split, title) in zip(axes, PANELS):
            panel = stats.loc[split].loc[list(GROUPS)]
            ax.bar(
                list(GROUPS),
                panel["mean"],
                width=0.7,
                yerr=panel["sem"],
                color=COLORS,
                alpha=0.8,
                linewidth=0,
                ecolor="black",
                capsize=5,
                error_kw={"elinewidth": 1.5, "capthick": 1.5},
            )
            ax.tick_params(axis="x", pad=10)
            ax.set_xlabel("Algorithm", labelpad=12)
            ax.set_title(title, pad=20)
        axes[0].set_ylabel("Normalized\nXP Reward", labelpad=12)
        axes[0].set_ylim(0, 1.05)
        axes[0].set_yticks([0, 0.5, 1.0])
        axes[1].tick_params(axis="y", labelleft=False)
        fig.tight_layout(pad=0.6, w_pad=0.8)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path)
        plt.close(fig)


if __name__ == "__main__":
    local = PROJECT_ROOT / "local_only" / "random3_xp"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=local / "evaluation")
    parser.add_argument(
        "--output", type=Path, default=local / "figures" / "random3_65k_normalized_combined.pdf"
    )
    args = parser.parse_args()
    plot_combined(load_statistics(args.results_dir), args.output)
    print(f"Saved: {args.output}")
