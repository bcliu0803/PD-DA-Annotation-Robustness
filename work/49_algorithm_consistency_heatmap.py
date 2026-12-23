#!/usr/bin/env python3
"""Pairwise Cohen's kappa and raw agreement for five algorithms x A/B."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.metrics import cohen_kappa_score


ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "work/results"
OUT = RES / "algorithm_consistency"
FIG = RES / "figures"


def logistic_calls():
    z = np.load(RES / "pc_discovery_design.npz", allow_pickle=True)
    x = sp.csr_matrix((z["X_data"], z["X_indices"], z["X_indptr"]),
                      shape=tuple(int(v) for v in z["X_shape"]))
    t = z["target_percentiles"].astype(np.float32)
    m = np.load(ROOT / "work/models/pc_a1e-4_conv/final_models.npz")
    cols = m["cols"].astype(np.int32)
    a = np.asarray(x[:, cols] @ m["coef_A"][:len(cols)] +
                   t @ m["coef_A"][len(cols):] + float(m["intercept_A"][0])) >= 0
    b = np.asarray(x[:, cols] @ m["coef_B"] + float(m["intercept_B"][0])) >= 0
    return a, b


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    calls = {}
    la, lb = logistic_calls()
    calls["Logistic A"], calls["Logistic B"] = la.astype(bool), lb.astype(bool)
    for prefix, name, cfg, label_col, positive in [
        ("singler", "SingleR", None, "pruned_label", "DA"),
        ("seurat", "Seurat", None, "predicted.id", "DA"),
        ("scmap", "scmap-cell", None, "label", "DA"),
        ("randomforest", "Random forest", None, "label", "DA"),
    ]:
        for cfg in ("A", "B"):
            d = pd.read_csv(RES / f"{prefix}_{cfg}_discovery.csv")
            calls[f"{name} {cfg}"] = d[label_col].astype(str).eq(positive).to_numpy()
    order = [
        "Logistic A", "Logistic B", "SingleR A", "SingleR B", "Seurat A", "Seurat B",
        "scmap-cell A", "scmap-cell B", "Random forest A", "Random forest B",
    ]
    n = len(order)
    kappa = np.zeros((n, n))
    agreement = np.zeros((n, n))
    for i, a in enumerate(order):
        for j, b in enumerate(order):
            agreement[i, j] = np.mean(calls[a] == calls[b])
            kappa[i, j] = cohen_kappa_score(calls[a], calls[b], labels=[False, True])
    pd.DataFrame(kappa, index=order, columns=order).to_csv(OUT / "pairwise_cohen_kappa.csv")
    pd.DataFrame(agreement, index=order, columns=order).to_csv(OUT / "pairwise_raw_agreement.csv")
    pd.DataFrame({"call": order, "DA_n": [int(calls[x].sum()) for x in order],
                  "DA_pct": [float(100 * calls[x].mean()) for x in order]}).to_csv(
        OUT / "algorithm_call_totals.csv", index=False
    )

    # Key summaries used in the text.
    idx = {name: i for i, name in enumerate(order)}
    summary = {
        "pairwise_kappa_range_off_diagonal": [
            float(kappa[~np.eye(n, dtype=bool)].min()),
            float(kappa[~np.eye(n, dtype=bool)].max()),
        ],
        "within_algorithm_A_vs_B_kappa": {
            name: float(kappa[idx[f"{name} A"], idx[f"{name} B"]])
            for name in ["Logistic", "SingleR", "Seurat", "scmap-cell", "Random forest"]
        },
        "logistic_A_vs_other_A_kappa": {
            name: float(kappa[idx["Logistic A"], idx[f"{name} A"]])
            for name in ["SingleR", "Seurat", "scmap-cell", "Random forest"]
        },
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(7.3, 6.4))
    im = ax.imshow(kappa, cmap="YlGnBu", vmin=-0.05, vmax=1.0)
    ax.set_xticks(range(n), order, rotation=50, ha="right", fontsize=7.2)
    ax.set_yticks(range(n), order, fontsize=7.2)
    for i in range(n):
        for j in range(n):
            val = kappa[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=6.6, color="white" if val > 0.55 else "black")
    # Box adjacent A/B pairs to make paired-ablation stability explicit.
    from matplotlib.patches import Rectangle
    for k in range(5):
        p = 2 * k
        ax.add_patch(Rectangle((p - .5, p - .5), 2, 2, fill=False, ec="#D55E00", lw=1.5))
    cbar = fig.colorbar(im, ax=ax, fraction=.046, pad=.04)
    cbar.set_label("Cohen's κ")
    ax.set_title("Pairwise agreement of per-nucleus DA calls")
    fig.tight_layout()
    fig.savefig(FIG / "FigPC10_algorithm_consistency_heatmap.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
