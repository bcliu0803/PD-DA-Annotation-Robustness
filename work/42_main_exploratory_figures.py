#!/usr/bin/env python3
"""Create two information-dense main-text composite exploratory figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "work/results"
FIG = RESULTS / "figures"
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
GREY = "#777777"


def figure8():
    mrna = pd.read_csv(
        RESULTS / "donor_signature/primary_PD_vs_control_age_sex_known_age.csv.gz"
    )
    protein = pd.read_csv(
        RESULTS / "proteomics/PXD037684_derived_gene_effects.csv.gz"
    )
    strong = (mrna["adj.P.Val"] < 0.05) & (mrna["logFC"].abs() >= 0.5)
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.65))
    ax = axes[0]
    ax.scatter(mrna.loc[~strong, "logFC"], -np.log10(mrna.loc[~strong, "P.Value"]),
               s=5, alpha=0.28, color=GREY, linewidth=0)
    ax.scatter(mrna.loc[strong, "logFC"], -np.log10(mrna.loc[strong, "P.Value"]),
               s=25, color=ORANGE, edgecolor="black", linewidth=0.3, zorder=3)
    for gene in ["AGTR1", "RAB3D", "TRPC6", "ALDH1A1"]:
        row = mrna[mrna.gene == gene].iloc[0]
        ax.text(row.logFC, -np.log10(row["P.Value"]) + 0.13, gene,
                fontsize=6.4, ha="center")
    ax.axvline(0, lw=0.5, color="black")
    ax.set_title("A  Donor-level DA signature")
    ax.set_xlabel("PD − control log2 fold change")
    ax.set_ylabel("−log10 nominal P")

    highlights = ["ALDH1A1", "AGTR1", "RAB3D", "TRPC6"]
    for ax, cohort, title in [
        (axes[1], "discovery", "B  Discovery protein cohort"),
        (axes[2], "replication", "C  Replication protein cohort"),
    ]:
        x = protein[protein.cohort == cohort].merge(mrna, on="gene", how="inner")
        rho = spearmanr(x.logFC, x.median_log2FC).statistic
        ax.scatter(x.logFC, x.median_log2FC, s=6, alpha=0.2, color=BLUE, linewidth=0)
        for gene in highlights:
            row = x[x.gene == gene]
            if len(row):
                row = row.iloc[0]
                ax.scatter([row.logFC], [row.median_log2FC], s=30,
                           color=ORANGE, edgecolor="black", linewidth=0.35, zorder=4)
                offsets = {
                    "ALDH1A1": (-0.38, -0.32) if cohort == "discovery" else (0.05, -0.16),
                    "AGTR1": (0.15, -0.22) if cohort == "discovery" else (0.05, 0.12),
                    "RAB3D": (0.02, 0.13),
                    "TRPC6": (0.02, 0.13),
                }
                dx, dy = offsets[gene]
                ax.text(row.logFC + dx, row.median_log2FC + dy, gene,
                        fontsize=6.3, ha="center")
        ax.axhline(0, lw=0.45, color="black")
        ax.axvline(0, lw=0.45, color="black")
        ax.set_xlabel("DA nuclear mRNA log2 fold change")
        ax.set_ylabel("Protein PD − control log2 effect")
        ax.set_title(title)
        ax.text(0.03, 0.96, f"Spearman ρ = {rho:.3f}\nn = {len(x):,}",
                transform=ax.transAxes, va="top", fontsize=7)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(FIG / "FigPC7_exploratory_signature_proteomics.png", bbox_inches="tight")
    plt.close(fig)


def figure9():
    ko = RESULTS / "scTenifoldKnk"
    s1 = pd.read_csv(ko / "production_TF_virtual_KO_scores_seed1.csv")
    s2 = pd.read_csv(ko / "production_TF_virtual_KO_scores_seed2.csv")
    seed = s1.merge(s2, on="TF", suffixes=("_1", "_2"))
    pilot = pd.read_csv(ko / "pilot_vs_production_TF_scores_seed1.csv")
    drug = pd.read_csv(RESULTS / "virtual_drug_screen/l1000fwd_candidate_aggregation.csv")
    repeated = drug[drug.queries_in_top50 == 4].copy()
    names = {
        "BRD-K31542390": "mycophenolic acid",
        "BRD-K01121114": "BRD-K01121114",
        "BRD-K87947369": "tozasertib",
        "BRD-U64289953": "XMD-1185H",
        "BRD-K04010869": "prostaglandin A1",
        "BRD-K50297939": "UTMB-00530",
        "BRD-A13122391": "triptolide",
    }
    repeated["label"] = repeated["pert_id"].map(names).fillna(repeated["pert_iname"])
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.2))

    ax = axes[0, 0]
    ax.scatter(seed.pearson_TF_specific_signed_vs_PD_t_1,
               seed.pearson_TF_specific_signed_vs_PD_t_2,
               s=13, alpha=0.65, color=BLUE, linewidth=0)
    ax.axhline(0, lw=0.45, color="black")
    ax.axvline(0, lw=0.45, color="black")
    ax.set_title("A  Virtual knockout: random seed")
    ax.set_xlabel("TF-specific weighted score, seed 1")
    ax.set_ylabel("TF-specific weighted score, seed 2")
    ax.text(0.03, 0.96, "ρ = 0.867\nTop-10 overlap = 3/10",
            transform=ax.transAxes, va="top", fontsize=7)

    ax = axes[0, 1]
    ax.scatter(pilot.pilot_TF_specific_weighted,
               pilot.production_TF_specific_weighted,
               s=18, alpha=0.7, color=GREEN, linewidth=0)
    ax.axhline(0, lw=0.45, color="black")
    ax.axvline(0, lw=0.45, color="black")
    ax.set_title("B  Virtual knockout: network threshold")
    ax.set_xlabel("TF-specific weighted score, 25% detection")
    ax.set_ylabel("TF-specific weighted score, 15% detection")
    ax.text(0.03, 0.96, "ρ = 0.920", transform=ax.transAxes, va="top", fontsize=7)

    ax = axes[1, 0]
    ax.scatter(pilot.pilot_TF_specific_direction,
               pilot.production_TF_specific_direction,
               s=18, alpha=0.75, color=PURPLE, linewidth=0)
    ax.axhline(0, lw=0.45, color="black")
    ax.axvline(0, lw=0.45, color="black")
    ax.set_title("C  Direction score is threshold-sensitive")
    ax.set_xlabel("TF-specific directional score, 25% detection")
    ax.set_ylabel("TF-specific directional score, 15% detection")
    ax.text(0.03, 0.96, "ρ = −0.473", transform=ax.transAxes, va="top", fontsize=7)

    ax = axes[1, 1]
    order = repeated.sort_values("best_q")
    y = -np.log10(order.best_q)
    ax.scatter(order.best_combined, y, s=50, color=ORANGE,
               edgecolor="black", linewidth=0.4, zorder=3)
    label_positions = {
        "mycophenolic acid": (-8.35, 0.96),
        "BRD-K01121114": (-7.80, 1.08),
        "tozasertib": (-6.95, 1.00),
        "XMD-1185H": (-6.50, 0.84),
        "triptolide": (-4.75, 0.74),
        "UTMB-00530": (-4.75, 0.66),
        "prostaglandin A1": (-4.75, 0.58),
    }
    for (_, row), yy in zip(order.iterrows(), y):
        tx, ty = label_positions[row.label]
        ax.annotate(
            row.label, xy=(row.best_combined, yy), xytext=(tx, ty),
            fontsize=6.2, ha="center", va="center",
            arrowprops={"arrowstyle": "-", "color": "#555555", "lw": 0.55},
        )
    ax.axhline(-np.log10(0.05), color="black", ls="--", lw=0.8)
    ax.text(-8.15, -np.log10(0.05) + 0.02, "q = 0.05",
            fontsize=7, va="bottom")
    ax.set_title("D  L1000FWD: repeated opposite candidates")
    ax.set_xlabel("Best opposite connectivity score")
    ax.set_ylabel("−log10 best q")
    ax.set_ylim(0.5, 1.38)
    ax.set_xlim(-8.45, -4.35)
    fig.tight_layout(h_pad=1.5, w_pad=1.2)
    fig.savefig(FIG / "FigPC8_exploratory_perturbation_drug.png", bbox_inches="tight")
    plt.close(fig)


def main():
    figure8()
    figure9()
    print(FIG / "FigPC7_exploratory_signature_proteomics.png")
    print(FIG / "FigPC8_exploratory_perturbation_drug.png")


if __name__ == "__main__":
    main()
