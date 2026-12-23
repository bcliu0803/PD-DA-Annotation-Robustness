#!/usr/bin/env python3
"""Core revision figure separating operating accuracy from Delta stability."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "work/results"
FIG = RES / "figures"
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 190,
})
BLUE = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#009E73"
PURPLE = "#CC79A7"
GREY = "#666666"


def main():
    donor = pd.read_csv(
        RES / "revision_audit/multiregion_per_donor_operating_metrics.csv"
    )
    threshold = pd.read_csv(
        RES / "revision_audit/discovery_threshold_joint_metrics.csv"
    )
    recall_summary = json.loads(
        (RES / "recall_bias/recall_disease_depth_summary.json").read_text(
            encoding="utf-8"
        )
    )
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.8))

    ax = axes[0]
    groups = [
        ("Parkinson\ndisease", donor[donor.disease == "Parkinson disease"]),
        ("Normal", donor[donor.disease == "normal"]),
    ]
    rng = np.random.default_rng(20261222)
    positions = []
    for gi, (_, sub) in enumerate(groups):
        for offset, col, color, label in [
            (-0.17, "A_recall", BLUE, "A"),
            (0.17, "B_recall", ORANGE, "B"),
        ]:
            pos = gi + offset
            values = sub[col].dropna().to_numpy() * 100
            jitter = rng.uniform(-0.045, 0.045, len(values))
            ax.scatter(pos + jitter, values, s=8, alpha=0.35, color=color, linewidth=0)
            ax.boxplot(
                values, positions=[pos], widths=0.22, showfliers=False,
                patch_artist=True,
                boxprops={"facecolor": "none", "edgecolor": color, "linewidth": 1},
                medianprops={"color": color, "linewidth": 1.5},
                whiskerprops={"color": color}, capprops={"color": color},
            )
            positions.append(label)
    ax.set_xticks([0, 1], ["Parkinson disease", "Normal"])
    ax.set_ylim(0, 65)
    ax.set_ylabel("Author-DA recall per donor, %")
    ax.set_title("A  Independent cohort: donor recall")
    ax.text(0.02, 0.97, "Blue: A   Orange: B", transform=ax.transAxes,
            va="top", fontsize=7)
    diff_a = recall_summary["mean_difference"]["A"]["difference_pd_minus_normal_pp"]
    diff_b = recall_summary["mean_difference"]["B"]["difference_pd_minus_normal_pp"]
    ax.text(
        0.02,
        0.90,
        f"Mean PD−control: A {diff_a:.2f} pp; B {diff_b:.2f} pp",
        transform=ax.transAxes,
        va="top",
        fontsize=6.4,
    )

    ax = axes[1]
    x = threshold.probability_threshold
    ax.plot(x, threshold.A_DA_like_recall * 100, "o-", ms=3, lw=1.1,
            color=BLUE, label="A recall")
    ax.plot(x, threshold.B_DA_like_recall * 100, "o--", ms=3, lw=1.1,
            color=BLUE, alpha=0.55, label="B recall")
    ax.plot(x, threshold.A_resolved_nonDA_specificity * 100, "s-", ms=3, lw=1.1,
            color=GREEN, label="A specificity")
    ax.plot(x, threshold.B_resolved_nonDA_specificity * 100, "s--", ms=3, lw=1.1,
            color=GREEN, alpha=0.55, label="B specificity")
    ax.set_xlabel("Probability threshold")
    ax.set_ylabel("Operating metric, %")
    ax.set_ylim(90, 100.5)
    ax.set_title("B  Discovery: recall, specificity, and Δ")
    ax2 = ax.twinx()
    ax2.plot(x, threshold.Delta_pp, "D-", ms=3, lw=1.1, color=ORANGE, label="Δ")
    ax2.axhline(0, lw=0.5, color=ORANGE, ls=":")
    ax2.set_ylabel("Δ, percentage points", color=ORANGE)
    ax2.tick_params(axis="y", colors=ORANGE)
    ax2.set_ylim(-1, 1)
    ax2.spines["top"].set_visible(False)
    handles1, labels1 = ax.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(handles1 + handles2, labels1 + labels2, fontsize=5.8,
              loc="lower left", frameon=False, ncol=2)

    ax = axes[2]
    cohorts = [
        ("GSE243639\nlogistic", 98.71, 98.53, 0.463, ORANGE),
        ("Multi-region\nlogistic", 10.64, 10.61, -0.086, BLUE),
        ("GSE329625\nSmart-seq", 36.57, 51.87, 5.024, PURPLE),
        ("GSE157783\nboundary", 77.03, 77.03, 0.0, GREEN),
    ]
    for label, rec_a, rec_b, delta, color in cohorts:
        ax.scatter([rec_a], [delta], s=45, color=color, edgecolor="black",
                   linewidth=0.35, zorder=3)
        if abs(rec_b - rec_a) > 0.1:
            ax.annotate(
                "", xy=(rec_b, delta), xytext=(rec_a, delta),
                arrowprops={"arrowstyle": "->", "color": color, "lw": 1.2},
            )
        ax.text(rec_a, delta + 0.33, label, fontsize=6.1, ha="center")
    ax.axhline(0, color="black", lw=0.55)
    ax.set_xlim(0, 105)
    ax.set_ylim(-1.5, 6.0)
    ax.set_xlabel("Recall vs author labels, % (A → B)")
    ax.set_ylabel("Paired-ablation Δ, percentage points")
    ax.set_title("C  Recall and Δ measure different properties")

    fig.tight_layout(w_pad=1.3)
    fig.savefig(FIG / "FigPC9_cross_platform_recall_delta.png", bbox_inches="tight")
    plt.close(fig)
    print(FIG / "FigPC9_cross_platform_recall_delta.png")


if __name__ == "__main__":
    main()
