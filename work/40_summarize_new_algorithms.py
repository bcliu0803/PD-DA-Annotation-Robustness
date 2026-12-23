#!/usr/bin/env python3
"""Summarize scmap-cell and random-forest paired-ablation comparators."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from scipy.stats import t as tdist


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "work/results"


def welch(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    delta = a.mean() - b.mean()
    critical95 = float(tdist.ppf(0.975, df))
    critical90 = float(tdist.ppf(0.95, df))
    return {
        "PD": float(a.mean()),
        "CTRL": float(b.mean()),
        "Delta": float(delta),
        "SE": float(se),
        "df": float(df),
        "CI95": [
            float(delta - critical95 * se),
            float(delta + critical95 * se),
        ],
        "CI90": [
            float(delta - critical90 * se),
            float(delta + critical90 * se),
        ],
    }


def summarize(prefix, output_prefix):
    a = pd.read_csv(RESULTS / f"{prefix}_A_discovery.csv")
    b = pd.read_csv(RESULTS / f"{prefix}_B_discovery.csv")
    if len(a) != 6196 or len(b) != 6196:
        raise RuntimeError(f"Unexpected row count for {prefix}")
    design = np.load(RESULTS / "pc_discovery_design.npz", allow_pickle=True)
    donors = design["donor_ids"].astype(str)
    sublabels = design["author_sublabel"].astype(str)
    reference_file = RESULTS / "pcfinal_discovery_donor_results_primary.csv"
    if not reference_file.exists():
        reference_file = RESULTS / "discovery_donor_results_primary.csv"
    reference = pd.read_csv(reference_file)
    donor_diagnosis = reference.set_index("donor")["diagnosis"].to_dict()
    label_a = a["label"].astype(str).eq("DA").to_numpy()
    label_b = b["label"].astype(str).eq("DA").to_numpy()
    rows = []
    for donor in sorted(set(donors)):
        mask = donors == donor
        pa, pb = 100 * label_a[mask].mean(), 100 * label_b[mask].mean()
        rows.append(
            {
                "donor": donor,
                "diagnosis": donor_diagnosis.get(donor, ""),
                "N": int(mask.sum()),
                "pA": float(pa),
                "pB": float(pb),
                "d": float(pb - pa),
            }
        )
    donor_table = pd.DataFrame(rows)
    donor_table.to_csv(RESULTS / f"{output_prefix}_donor_results.csv", index=False)
    invalid_diag = donor_table["diagnosis"].eq("").any()
    if invalid_diag:
        raise RuntimeError("Missing diagnosis mapping for one or more donors")

    da_like = np.isin(sublabels, ["neurons00", "neurons01"])
    resolved_non = np.isin(sublabels, ["neurons02", "neurons03", "neurons04", "neurons05"])

    def metrics(labels):
        sensitivity = labels[da_like].mean()
        specificity = (~labels[resolved_non]).mean()
        precision = (
            labels[da_like].sum() / max((labels[da_like].sum() + (~labels)[resolved_non].sum()), 1)
        )
        f1_da = 2 * precision * sensitivity / max(precision + sensitivity, np.finfo(float).eps)
        f1_non = 2 * specificity * specificity / max(specificity + specificity, np.finfo(float).eps)
        return {
            "DA_like_sensitivity": float(sensitivity),
            "resolved_nonDA_specificity": float(specificity),
            "macro_F1_resolved": float((f1_da + f1_non) / 2),
        }

    pd_d = donor_table.loc[donor_table["diagnosis"] == "PD", "d"]
    ctrl_d = donor_table.loc[donor_table["diagnosis"] == "CTRL", "d"]
    summary = {
        "A": {
            "nDA": int(label_a.sum()),
            "DA_pct": float(100 * label_a.mean()),
            "mean_score_DA": float(a["score_DA"].mean()),
            **metrics(label_a),
        },
        "B": {
            "nDA": int(label_b.sum()),
            "DA_pct": float(100 * label_b.mean()),
            "mean_score_DA": float(b["score_DA"].mean()),
            **metrics(label_b),
        },
        "A_vs_B": {
            "label_flips": int((label_a != label_b).sum()),
            "A_only": int((label_a & ~label_b).sum()),
            "B_only": int((~label_a & label_b).sum()),
            "score_corr": float(pearsonr(a["score_DA"], b["score_DA"]).statistic),
        },
        "delta": welch(pd_d, ctrl_d),
    }
    (RESULTS / f"{output_prefix}_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(prefix, json.dumps(summary, indent=2))


def main():
    summarize("scmap", "scmap")
    summarize("randomforest", "randomforest")


if __name__ == "__main__":
    main()
