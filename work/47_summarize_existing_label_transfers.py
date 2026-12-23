#!/usr/bin/env python3
"""Recreate SingleR and Seurat donor summaries from their per-cell outputs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "work/results"


def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    delta = a.mean() - b.mean()
    ci = 1.959963984540054 * se
    return {
        "PD": float(a.mean()), "CTRL": float(b.mean()), "Delta": float(delta),
        "SE": float(se), "df": float(df), "CI95": [float(delta - ci), float(delta + ci)],
    }


def summarize(prefix, label_col, score_col):
    a = pd.read_csv(RESULTS / f"{prefix}_A_discovery.csv")
    b = pd.read_csv(RESULTS / f"{prefix}_B_discovery.csv")
    design = np.load(RESULTS / "pc_discovery_design.npz", allow_pickle=True)
    donors = design["donor_ids"].astype(str)
    sublabels = design["author_sublabel"].astype(str)
    reference_file = RESULTS / "pcfinal_discovery_donor_results_primary.csv"
    if not reference_file.exists():
        reference_file = RESULTS / "discovery_donor_results_primary.csv"
    reference = pd.read_csv(reference_file)
    diagnosis = reference.set_index("donor")["diagnosis"].to_dict()
    la = a[label_col].astype(str).eq("DA").to_numpy()
    lb = b[label_col].astype(str).eq("DA").to_numpy()
    rows = []
    for donor in sorted(set(donors)):
        mask = donors == donor
        pa, pb = 100 * la[mask].mean(), 100 * lb[mask].mean()
        rows.append({"donor": donor, "diagnosis": diagnosis[donor], "N": int(mask.sum()),
                     "pA": float(pa), "pB": float(pb), "d": float(pb - pa)})
    donors_out = pd.DataFrame(rows)
    donors_out.to_csv(RESULTS / f"{prefix}_donor_results.csv", index=False)
    da_like = np.isin(sublabels, ["neurons00", "neurons01"])
    resolved_non = np.isin(sublabels, ["neurons02", "neurons03", "neurons04", "neurons05"])

    def metrics(labels):
        sensitivity = labels[da_like].mean()
        specificity = (~labels[resolved_non]).mean()
        precision = labels[da_like].sum() / max(labels[da_like].sum() + (~labels)[resolved_non].sum(), 1)
        f1a = 2 * precision * sensitivity / max(precision + sensitivity, np.finfo(float).eps)
        return {"DA_like_sensitivity": float(sensitivity),
                "resolved_nonDA_specificity": float(specificity),
                "macro_F1_resolved": float((f1a + specificity) / 2)}

    pd_d = donors_out[donors_out.diagnosis == "PD"].d
    ctrl_d = donors_out[donors_out.diagnosis == "CTRL"].d
    summary = {
        "A": {"nDA": int(la.sum()), "DA_pct": float(100 * la.mean()),
              "mean_score_DA": float(a[score_col].mean()), **metrics(la)},
        "B": {"nDA": int(lb.sum()), "DA_pct": float(100 * lb.mean()),
              "mean_score_DA": float(b[score_col].mean()), **metrics(lb)},
        "A_vs_B": {"label_flips": int((la != lb).sum()), "A_only": int((la & ~lb).sum()),
                    "B_only": int((~la & lb).sum()),
                    "score_corr": float(pearsonr(a[score_col], b[score_col]).statistic)},
        "delta": welch(pd_d, ctrl_d),
    }
    (RESULTS / f"{prefix}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    print("SingleR", json.dumps(summarize("singler", "pruned_label", "score_DA"), indent=2))
    print("Seurat", json.dumps(summarize("seurat", "predicted.id", "prediction.score.DA"), indent=2))


if __name__ == "__main__":
    main()
