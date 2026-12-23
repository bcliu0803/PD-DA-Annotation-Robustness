#!/usr/bin/env python3
"""Generate publication-style diagnostic figures for the first discovery run."""
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "work", "results")
FIG = os.path.join(RES, "figures")
os.makedirs(FIG, exist_ok=True)

NAVY = "#1F4E79"
BLUE = "#2F75B5"
RED = "#C0392B"
GRAY = "#7F8C8D"


def style(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=9)
    ax.grid(axis="y", alpha=0.18, linewidth=0.7)


def fig_reference():
    d = np.load(os.path.join(RES, "reference_design.npz"), allow_pickle=True)
    y = d["labels"].astype(np.int8)
    scores = {m: np.full(len(y), np.nan, np.float32) for m in ("A", "B")}
    for held in range(8):
        z = np.load(os.path.join(ROOT, "work", "models", "coverage_a1e-5", f"oof_fold_{held}.npz"))
        scores["A"][z["rows"]] = z["score_A"]
        scores["B"][z["rows"]] = z["score_B"]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0))
    for m, ls, color in [("A", "-", NAVY), ("B", "--", RED)]:
        fpr, tpr, _ = roc_curve(y, scores[m])
        axes[0].plot(fpr, tpr, ls, color=color, lw=2, label=f"{m}  AUROC={roc_auc_score(y, scores[m]):.4f}")
    axes[0].plot([0, 1], [0, 1], color=GRAY, lw=1, ls=":")
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="Control-reference LOSO ROC")
    axes[0].legend(frameon=False, fontsize=9)
    # Score distribution subsampled for visibility.
    rng = np.random.default_rng(1)
    pos = rng.choice(np.flatnonzero(y == 1), size=3000, replace=False)
    neg = rng.choice(np.flatnonzero(y == 0), size=3000, replace=False)
    bins = np.linspace(-1200, 1300, 100)
    for m, color, offset in [("A", NAVY, 0), ("B", RED, 0)]:
        axes[1].hist(scores[m][neg], bins=bins, histtype="step", lw=1.8, color=color, ls="-" if m == "A" else "--", density=True, label=f"{m} non-DA")
        axes[1].hist(scores[m][pos], bins=bins, histtype="step", lw=1.8, color=color, ls="-." if m == "A" else ":", density=True, label=f"{m} DA")
    axes[1].axvline(0, color="black", lw=1, alpha=0.7)
    axes[1].set(yscale="log", xlabel="Decision score", ylabel="Density (log scale)", title="Out-of-fold scores (3,000/class shown)")
    axes[1].legend(frameon=False, fontsize=7.5, ncol=2)
    for ax in axes:
        style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "FigR1_reference_oof.png"), dpi=220)
    plt.close(fig)


def fig_primary():
    df = pd.read_csv(os.path.join(RES, "discovery_donor_results_primary.csv"))
    primary = json.load(open(os.path.join(RES, "discovery_primary_results.json"), encoding="utf-8"))["methods"]["primary_logit_0"]
    rob = json.load(open(os.path.join(RES, "discovery_robustness.json"), encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2), gridspec_kw={"width_ratios": [1.05, 1]})
    ax = axes[0]
    for _, r in df.iterrows():
        color = RED if r.diagnosis == "PD" else BLUE
        ax.plot([0, 1], [r.pA_pct, r.pB_pct], "-o", color=color, alpha=0.62, lw=1.4, ms=3.2)
    ax.set_xticks([0, 1], ["A\nfour markers", "B\nmarkers removed + retrained"])
    ax.set_ylabel("Predicted DA-label proportion among neurons (%)")
    ax.set_title("Paired donor label proportions")
    ax.set_xlim(-0.25, 1.25)
    style(ax)
    ax.plot([], [], color=RED, label="PD")
    ax.plot([], [], color=BLUE, label="Control")
    ax.legend(frameon=False)

    ax = axes[1]
    rng = np.random.default_rng(2)
    groups = ["PD", "CTRL"]
    vals = [df.loc[df.diagnosis == g, "d_B_minus_A_pp"].values for g in groups]
    for i, (g, v) in enumerate(zip(groups, vals)):
        x = i + rng.uniform(-0.07, 0.07, len(v))
        ax.scatter(x, v, s=38, color=RED if g == "PD" else BLUE, alpha=0.9, edgecolor="white", linewidth=0.5, zorder=3)
        ax.hlines(v.mean(), i - 0.22, i + 0.22, color="black", lw=1.8)
    ax.axhline(0, color=GRAY, lw=1, ls=":")
    ax.set_xticks([0, 1], ["PD", "Control"])
    ax.set_ylabel("Donor change d = pB − pA (percentage points)")
    ax.set_title("Within-donor label shift")
    ci = primary["d_change_primary_Delta_pp"]["CI95_normal_t"]
    ax.text(
        0.02,
        0.03,
        f"Δ = {primary['d_change_primary_Delta_pp']['difference_PD_minus_CTRL']:+.2f} pp\n95% CI {ci[0]:+.2f} to {ci[1]:+.2f}",
        transform=ax.transAxes,
        fontsize=9,
        va="bottom",
        bbox=dict(facecolor="white", edgecolor="#C9D3DA", boxstyle="round,pad=0.35"),
    )
    style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "Fig1_discovery_primary.png"), dpi=220)
    plt.close(fig)


def fig_sensitivity():
    j = json.load(open(os.path.join(RES, "discovery_primary_results.json"), encoding="utf-8"))
    curve = pd.read_csv(os.path.join(RES, "discovery_threshold_curve.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0), gridspec_kw={"width_ratios": [1.05, 1]})
    ax = axes[0]
    labels = ["Primary\nlogit ≥ 0", "Specificity\n95% pooled", "Specificity\n99% pooled"]
    keys = ["primary_logit_0", "specificity_95_pooled", "specificity_99_pooled"]
    est, lo, hi = [], [], []
    for k in keys:
        d = j["methods"][k]["d_change_primary_Delta_pp"]
        est.append(d["difference_PD_minus_CTRL"])
        lo.append(d["CI95_normal_t"][0])
        hi.append(d["CI95_normal_t"][1])
    y = np.arange(len(keys))
    ax.errorbar(est, y, xerr=[np.array(est) - np.array(lo), np.array(hi) - np.array(est)], fmt="o", color=NAVY, ecolor=NAVY, capsize=4, lw=1.8, ms=6)
    ax.axvline(0, color=GRAY, lw=1, ls=":")
    ax.axvspan(-2, 2, color="#E8F5E9", zorder=0)
    ax.set_yticks(y, labels)
    ax.set_xlabel("Δ: change in PD−control label-proportion contrast (pp)")
    ax.set_title("Calibration-threshold sensitivity")
    ax.set_xlim(-2.6, 2.6)
    ax.text(0.98, 0.04, "shaded: ±2 pp descriptive band", transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color="#2E7D32")
    style(ax)

    ax = axes[1]
    ax.plot(curve.probability_threshold, curve.Delta_pp, "-o", color=RED, lw=1.8, ms=5)
    ax.axhline(0, color=GRAY, lw=1, ls=":")
    ax.axhspan(-2, 2, color="#E8F5E9", zorder=0)
    ax.set_xlabel("Nominal probability threshold")
    ax.set_ylabel("Δ (percentage points)")
    ax.set_title("Full threshold curve")
    ax.set_ylim(-2.5, 2.5)
    style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "Fig2_discovery_sensitivity.png"), dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    fig_reference()
    fig_primary()
    fig_sensitivity()
    print("figures written to", FIG)
