#!/usr/bin/env python3
import json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "work", "results")
FIG = os.path.join(RES, "figures")
RED, BLUE, GRAY, NAVY = "#C0392B", "#2F75B5", "#7F8C8D", "#1F4E79"

df = pd.read_csv(os.path.join(RES, "external_donor_results_primary.csv"))
j = json.load(open(os.path.join(RES, "external_results.json"), encoding="utf-8"))
ja = json.load(open(os.path.join(RES, "alt_a1e-4_external_results.json"), encoding="utf-8"))
fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2), gridspec_kw={"width_ratios": [1.05, 1]})
ax = axes[0]
for _, r in df.iterrows():
    if r.disease_group == "CTR":
        c = BLUE
    elif r.disease_group.startswith("PD_"):
        c = RED
    else:
        c = GRAY
    ax.plot([0, 1], [r.pA_pct, r.pB_pct], "-o", color=c, alpha=0.58, lw=1.3, ms=3.0)
ax.set_xticks([0, 1], ["A\nfour markers", "B\nmarkers removed + retrained"])
ax.set_ylabel("Predicted DA-label proportion among neurons (%)")
ax.set_title("GSE329625: paired sample proportions")
ax.plot([], [], color=RED, label="PD")
ax.plot([], [], color=BLUE, label="Control")
ax.plot([], [], color=GRAY, label="ILBD")
ax.legend(frameon=False, fontsize=8, loc="upper left")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis="y", alpha=0.18)

ax = axes[1]
items = [
    ("Discovery α=1e−5", json.load(open(os.path.join(RES, "discovery_primary_results.json"), encoding="utf-8"))["methods"]["primary_logit_0"]["d_change_primary_Delta_pp"]["difference_PD_minus_CTRL"], json.load(open(os.path.join(RES, "discovery_primary_results.json"), encoding="utf-8"))["methods"]["primary_logit_0"]["d_change_primary_Delta_pp"]["CI95_normal_t"], NAVY),
    ("Discovery α=1e−4", json.load(open(os.path.join(RES, "alt_a1e-4_discovery_primary_results.json"), encoding="utf-8"))["methods"]["primary_logit_0"]["d_change_primary_Delta_pp"]["difference_PD_minus_CTRL"], json.load(open(os.path.join(RES, "alt_a1e-4_discovery_primary_results.json"), encoding="utf-8"))["methods"]["primary_logit_0"]["d_change_primary_Delta_pp"]["CI95_normal_t"], NAVY),
    ("External α=1e−5", j["PD_vs_CTRL"]["Delta_pp"]["difference_PD_minus_CTRL"], j["PD_vs_CTRL"]["Delta_pp"]["CI95_t"], RED),
    ("External α=1e−4", ja["PD_vs_CTRL"]["Delta_pp"]["difference_PD_minus_CTRL"], ja["PD_vs_CTRL"]["Delta_pp"]["CI95_t"], RED),
]
y = np.arange(len(items))[::-1]
for yy, (_, est, ci, color) in zip(y, items):
    ax.errorbar(est, yy, xerr=[[est - ci[0]], [ci[1] - est]], fmt="o", color=color, capsize=4, lw=1.8, ms=6)
ax.axvline(0, color=GRAY, ls=":", lw=1)
ax.set_yticks(y, [x[0] for x in items])
ax.set_xlabel("Δ (percentage points)")
ax.set_title("Δ across analysis settings")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis="x", alpha=0.18)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "Fig3_external_validation.png"), dpi=220)
print("wrote external figure")
