#!/usr/bin/env python3
"""Create donor-nested Figure 2 and per-fold supplementary audit figure."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from sklearn.metrics import roc_curve, roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "work/results"
MODEL = ROOT / "work/models/nested_reference_validation_v1"
OUT = RES / "nested_validation"
FIG = RES / "figures"
COLORS = {"A": "#0072B2", "B": "#D55E00"}


def pooled_scores():
    design = np.load(RES / "pc_reference_design.npz", allow_pickle=True)
    labels = design["labels"].astype(np.int8)
    original = {method: np.zeros(len(labels), np.float32) for method in ("A", "B")}
    for held in range(8):
        fold = np.load(
            ROOT / f"work/models/pc_a1e-4_conv/oof_fold_{held}.npz"
        )
        for method in ("A", "B"):
            original[method][fold["rows"]] = fold[f"score_{method}"]
    workflows = {"original": original}
    for workflow in ("corrected_fixed", "nested"):
        workflows[workflow] = {
            method: np.zeros(len(labels), np.float32) for method in ("A", "B")
        }
        for held in range(8):
            fold = np.load(MODEL / f"fold_{held}.npz")
            for method in ("A", "B"):
                workflows[workflow][method][fold["rows"]] = fold[
                    f"{workflow}_{method}"
                ]
    return labels, workflows


def metric_row(labels, scores):
    pred = scores >= 0
    from sklearn.metrics import average_precision_score

    return {
        "auroc": float(roc_auc_score(labels, scores)),
        "auprc": float(average_precision_score(labels, scores)),
        "da_recall": float(pred[labels == 1].mean()),
        "non_da_specificity": float((~pred[labels == 0]).mean()),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    labels, workflows = pooled_scores()
    pooled_rows = []
    for workflow, by_method in workflows.items():
        for method, score in by_method.items():
            pooled_rows.append(
                {"workflow": workflow, "method": method, **metric_row(labels, score)}
            )
    pooled = pd.DataFrame(pooled_rows)
    pooled.to_csv(OUT / "pooled_reference_workflow_metrics.csv", index=False)

    fold_rows = []
    original_metrics = json.loads(
        (ROOT / "work/models/pc_a1e-4_conv/metrics.json").read_text(encoding="utf-8")
    )
    for item in original_metrics:
        fold_rows.append(
            {
                "workflow": "original",
                "method": item["method"],
                "outer_fold": item["held_donor_index"],
                "alpha": item["alpha"],
                "auroc": item["auroc"],
                "auprc": item["auprc"],
                "da_recall": item["thresholds"]["0.5"]["DA_recall"],
                "non_da_specificity": item["thresholds"]["0.5"]["nonDA_specificity"],
            }
        )
    for held in range(8):
        info = json.loads((MODEL / f"fold_{held}.json").read_text(encoding="utf-8"))
        for workflow in ("corrected_fixed", "nested"):
            for method in ("A", "B"):
                item = info["fit_info"][f"{workflow}_{method}"]
                fold_rows.append(
                    {
                        "workflow": workflow,
                        "method": method,
                        "outer_fold": held,
                        "alpha": item["alpha"],
                        **item["metrics"],
                    }
                )
    folds = pd.DataFrame(fold_rows)
    folds.to_csv(OUT / "per_fold_reference_workflow_metrics.csv", index=False)

    fig, axes = plt.subplots(1, 4, figsize=(15.8, 3.9))
    ax = axes[0]
    for method in ("A", "B"):
        fpr, tpr, _ = roc_curve(labels, workflows["nested"][method])
        auc = roc_auc_score(labels, workflows["nested"][method])
        ax.plot(
            fpr,
            tpr,
            color=COLORS[method],
            lw=1.8,
            ls="-" if method == "A" else "--",
            label=f"Nested {method}, AUROC={auc:.6f}",
        )
    ax.plot([0, 1], [0, 1], ":", color="#888888", lw=0.8)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("A  Donor-nested ROC", loc="left")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    ax.grid(alpha=0.15)
    inset = inset_axes(ax, width="45%", height="42%", loc="center right", borderpad=0.8)
    for method in ("A", "B"):
        fpr, tpr, _ = roc_curve(labels, workflows["nested"][method])
        inset.plot(fpr, tpr, color=COLORS[method], lw=1.2, ls="-" if method == "A" else "--")
    inset.set_xlim(0, 0.08)
    inset.set_ylim(0.88, 1.005)
    inset.tick_params(labelsize=5.5)
    inset.set_title("Low-FPR region", fontsize=6.5, pad=2)
    inset.grid(alpha=0.12)

    workflow_labels = {
        "original": "Original",
        "corrected_fixed": "Pool-corrected\nfixed α",
        "nested": "Fully nested",
    }
    x = np.arange(3)
    for panel, metric, title, ylim in [
        (axes[1], "auroc", "B  Pooled AUROC", (0.9970, 0.99925)),
        (axes[2], "auprc", "C  Pooled AUPRC", (0.9938, 0.9975)),
    ]:
        for offset, method in [(-0.08, "A"), (0.08, "B")]:
            values = [
                pooled.loc[
                    (pooled.workflow == workflow) & (pooled.method == method), metric
                ].iloc[0]
                for workflow in ("original", "corrected_fixed", "nested")
            ]
            panel.plot(
                x + offset,
                values,
                "-o",
                color=COLORS[method],
                lw=1.2,
                ms=5,
                label=f"Configuration {method}",
            )
        panel.set_xticks(x, [workflow_labels[w] for w in ("original", "corrected_fixed", "nested")])
        panel.set_ylim(*ylim)
        panel.set_title(title, loc="left")
        panel.grid(axis="y", alpha=0.15)
        panel.legend(frameon=False, fontsize=7, loc="best")
    ax_d = axes[3]
    for method, offset, marker in [("A", -0.06, "o"), ("B", 0.06, "^")]:
        sub = folds[(folds.method == method) & (folds.workflow == "nested")].sort_values("outer_fold")
        ax_d.plot(
            sub.outer_fold.to_numpy() + 1 + offset,
            sub.da_recall.to_numpy() * 100,
            marker=marker,
            lw=1.4,
            color=COLORS[method],
            label=f"Nested {method}",
        )
    ax_d.axvspan(6.55, 7.45, color="#F4D35E", alpha=0.25)
    ax_d.set_xticks(range(1, 9))
    ax_d.set_ylim(50, 103)
    ax_d.set_xlabel("Held-out donor fold")
    ax_d.set_ylabel("DA recall at score ≥ 0, %")
    ax_d.set_title("D  Donor recall at fixed threshold", loc="left")
    ax_d.grid(axis="y", alpha=0.15)
    ax_d.legend(frameon=False, fontsize=7, loc="lower left")

    fig.tight_layout(w_pad=1.0)
    fig.savefig(FIG / "FigPC1_reference_oof.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8), sharey=True)
    for ax, method in zip(axes, ("A", "B")):
        for workflow, color, marker in [
            ("original", "#555555", "o"),
            ("corrected_fixed", "#009E73", "s"),
            ("nested", "#0072B2", "^"),
        ]:
            sub = folds[
                (folds.method == method) & (folds.workflow == workflow)
            ].sort_values("outer_fold")
            ax.plot(
                sub.outer_fold,
                sub.auroc,
                marker=marker,
                color=color,
                lw=1.1,
                ms=4,
                label=workflow.replace("_", " "),
            )
        ax.set_title(f"Configuration {method}", loc="left")
        ax.set_xlabel("Held-out donor index")
        ax.set_xticks(range(8))
        ax.grid(alpha=0.15)
    axes[0].set_ylabel("Held-out donor AUROC")
    axes[1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(
        FIG / "FigAudit_S3_nested_reference_by_donor.png",
        dpi=220,
        bbox_inches="tight",
    )
    plt.close(fig)
    print(pooled.to_string(index=False))
    print(folds.to_string(index=False))


if __name__ == "__main__":
    main()
