#!/usr/bin/env python3
"""Generate diagnostic figures for the advanced enhancement analyses."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "work/results/figures"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 180,
    }
)
ORANGE = "#D55E00"
BLUE = "#0072B2"
TEAL = "#009E73"
PURPLE = "#CC79A7"
GREY = "#777777"


def donor_signature():
    d = pd.read_csv(
        ROOT
        / "work/results/donor_signature/primary_PD_vs_control_age_sex_known_age.csv.gz"
    )
    strong = (d["adj.P.Val"] < 0.05) & (d["logFC"].abs() >= 0.5)
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.scatter(d.loc[~strong, "logFC"], -np.log10(d.loc[~strong, "P.Value"]),
               s=7, alpha=0.35, color=GREY, linewidth=0)
    ax.scatter(d.loc[strong, "logFC"], -np.log10(d.loc[strong, "P.Value"]),
               s=24, color=ORANGE, edgecolor="black", linewidth=0.3)
    labels = list(d.loc[strong, "gene"]) + ["ZFP90", "PBX1", "SMARCA4", "CREB1"]
    for gene in dict.fromkeys(labels):
        row = d[d["gene"] == gene]
        if len(row):
            x = float(row["logFC"].iloc[0])
            y = -np.log10(float(row["P.Value"].iloc[0]))
            ax.text(x, y + 0.12, gene, fontsize=6.5, ha="center")
    ax.axvline(0, color="black", lw=0.5)
    ax.axhline(-np.log10(0.05), color="black", lw=0.5, ls="--")
    ax.set_xlabel("PD versus control log2 fold change (donor pseudobulk)")
    ax.set_ylabel("-log10 nominal P")
    ax.set_title("Donor-level DA transcriptional signature")
    fig.tight_layout()
    fig.savefig(FIG / "EnhancementS1_donor_signature.png", bbox_inches="tight")
    plt.close(fig)


def ko_stability():
    ko = ROOT / "work/results/scTenifoldKnk"
    s1 = pd.read_csv(ko / "production_TF_virtual_KO_scores_seed1.csv")
    s2 = pd.read_csv(ko / "production_TF_virtual_KO_scores_seed2.csv")
    seed = s1.merge(s2, on="TF", suffixes=("_1", "_2"))
    pilot = pd.read_csv(ko / "pilot_vs_production_TF_scores_seed1.csv")
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.4))
    axes[0].scatter(seed["pearson_TF_specific_signed_vs_PD_t_1"],
                    seed["pearson_TF_specific_signed_vs_PD_t_2"],
                    s=12, alpha=0.65, color=BLUE, linewidth=0)
    axes[0].axhline(0, color="black", lw=0.4)
    axes[0].axvline(0, color="black", lw=0.4)
    axes[0].set_title("Random seed\nTF-specific weighted score")
    axes[0].text(0.03, 0.95, "rho = 0.867\nTop-10 overlap = 3/10",
                 transform=axes[0].transAxes, va="top", fontsize=7)
    axes[0].set_xlabel("seed 1")
    axes[0].set_ylabel("seed 2")

    axes[1].scatter(pilot["pilot_TF_specific_weighted"],
                    pilot["production_TF_specific_weighted"],
                    s=16, alpha=0.7, color=TEAL, linewidth=0)
    axes[1].axhline(0, color="black", lw=0.4)
    axes[1].axvline(0, color="black", lw=0.4)
    axes[1].set_title("Network expression threshold\nTF-specific weighted score")
    axes[1].text(0.03, 0.95, "rho = 0.920", transform=axes[1].transAxes,
                 va="top", fontsize=7)
    axes[1].set_xlabel("25% detection network")
    axes[1].set_ylabel("15% detection network")

    axes[2].scatter(pilot["pilot_TF_specific_direction"],
                    pilot["production_TF_specific_direction"],
                    s=16, alpha=0.7, color=PURPLE, linewidth=0)
    axes[2].axhline(0, color="black", lw=0.4)
    axes[2].axvline(0, color="black", lw=0.4)
    axes[2].set_title("Network expression threshold\nTF-specific direction score")
    axes[2].text(0.03, 0.95, "rho = -0.473", transform=axes[2].transAxes,
                 va="top", fontsize=7)
    axes[2].set_xlabel("25% detection network")
    axes[2].set_ylabel("15% detection network")
    fig.tight_layout()
    fig.savefig(FIG / "EnhancementS2_virtual_KO_stability.png", bbox_inches="tight")
    plt.close(fig)


def drug_screen():
    drug = ROOT / "work/results/virtual_drug_screen"
    candidates = pd.read_csv(drug / "l1000fwd_candidate_aggregation.csv")
    repeated = candidates[candidates["queries_in_top50"] == 4].copy()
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
    order = repeated.sort_values("best_q")
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.scatter(order["best_combined"], -np.log10(order["best_q"]),
               s=45, color=ORANGE, edgecolor="black", linewidth=0.4)
    adjust = {
        "triptolide": (-0.08, 0.04),
        "UTMB-00530": (0.02, 0.015),
        "prostaglandin A1": (0.02, -0.028),
    }
    for _, row in order.iterrows():
        y = -np.log10(row["best_q"])
        dx, dy = adjust.get(row["label"], (0.0, 0.02))
        ax.text(row["best_combined"] + dx, y + dy,
                row["label"], fontsize=6.5, ha="center")
    ax.axhline(-np.log10(0.05), color="black", ls="--", lw=0.8)
    ax.text(ax.get_xlim()[0], -np.log10(0.05) + 0.02, "q = 0.05",
            fontsize=7, va="bottom")
    ax.set_xlabel("Best opposite connectivity score")
    ax.set_ylabel("-log10 best q")
    ax.set_title("Compounds repeated in all four L1000FWD top-50 lists")
    fig.tight_layout()
    fig.savefig(FIG / "EnhancementS3_virtual_drug_triage.png", bbox_inches="tight")
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    donor_signature()
    ko_stability()
    drug_screen()
    print("WROTE", FIG)


if __name__ == "__main__":
    main()
