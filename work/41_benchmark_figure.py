#!/usr/bin/env python3
"""Create the equivalence-benchmark forest plot."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "work/results/figures"
TABLE = ROOT / "work/results/benchmark/TOST_equivalence_benchmark.csv"


def main():
    d = pd.read_csv(TABLE)
    d["ci_low"] = d["ci95_welch_low"]
    d["ci_high"] = d["ci95_welch_high"]
    labels = {
        "discovery_logistic_primary": "Logistic: discovery",
        "independent_multiregion_logistic": "Logistic: independent",
        "discovery_specificity95_logistic": "Logistic: specificity 95%",
        "discovery_specificity99_logistic": "Logistic: specificity 99%",
        "discovery_min50_nuclei_logistic": "Logistic: ≥50 nuclei",
        "discovery_singler": "SingleR",
        "discovery_seurat_anchor_transfer": "Seurat transfer",
        "discovery_scmap-cell": "scmap-cell",
        "discovery_random_forest": "Random forest",
        "external_GSE329625_logistic": "Smart-seq transport",
    }
    order = list(labels)
    d = d.set_index("analysis").loc[order].reset_index()
    d["label"] = d["analysis"].map(labels)
    fig, (ax, notes) = plt.subplots(
        1,
        2,
        figsize=(10.2, 4.4),
        gridspec_kw={"width_ratios": [1.55, 1.45], "wspace": 0.02},
    )
    ax.axvspan(-2, 2, color="#D9E8D2", alpha=0.7, lw=0)
    ax.axvline(0, color="black", lw=0.8)
    for y, row in d.iterrows():
        passed = bool(row["equivalent_margin2"])
        color = "#0072B2" if passed else "#D55E00"
        ax.errorbar(
            row["estimate_pp"], y,
            xerr=[[row["estimate_pp"] - row["ci_low"]],
                  [row["ci_high"] - row["estimate_pp"]]],
            fmt="o", color=color, ecolor=color, elinewidth=1.2, capsize=2,
            markersize=5,
        )
        marks = "/".join(
            "Y" if bool(row[f"equivalent_margin{m}"]) else "N"
            for m in (1, 2, 3)
        )
        q_text = (
            "—"
            if bool(row["is_primary_discovery_logistic"])
            else f"{row['q_tost_margin2_fdr']:.3g}"
        )
        notes.text(
            0.04,
            y,
            f"{marks}   {row['p_tost_margin2']:.3g}   {q_text}",
            va="center",
            ha="left",
            fontsize=6.9,
            fontfamily="DejaVu Sans Mono",
            color=color,
        )
    ax.set_yticks(range(len(d)), d["label"])
    ax.invert_yaxis()
    ax.set_xlim(-4.8, 12.2)
    ax.set_xlabel("Change in PD–control contrast, percentage points")
    ax.set_title("Δ and 95% Welch confidence interval", loc="left", fontsize=8.5)
    ax.axvline(-2, color="black", lw=0.6, ls="--")
    ax.axvline(2, color="black", lw=0.6, ls="--")
    for margin, style in [(-1, ":"), (1, ":"), (-3, "-."), (3, "-.")]:
        ax.axvline(margin, color="#555555", lw=0.55, ls=style)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    notes.set_xlim(0, 1)
    notes.set_ylim(len(d) - 0.5, -0.5)
    notes.set_xticks([])
    notes.set_yticks([])
    notes.set_title("Unadjusted Y/N   Raw P₂   FDR q₂", loc="left", fontsize=8.5)
    for side in ("top", "right", "bottom"):
        notes.spines[side].set_visible(False)
    notes.spines["left"].set_color("#B8B8B8")
    notes.spines["left"].set_linewidth(0.6)

    fig.suptitle(
        "Post hoc equivalence benchmark at ±1, ±2, and ±3 points",
        fontsize=11,
        fontweight="bold",
        y=1.01,
    )
    fig.subplots_adjust(left=0.16, right=0.99, bottom=0.17, top=0.84, wspace=0.02)
    fig.savefig(FIG / "FigPC6_equivalence_benchmark.png", bbox_inches="tight")
    plt.close(fig)
    print(FIG / "FigPC6_equivalence_benchmark.png")


if __name__ == "__main__":
    main()
