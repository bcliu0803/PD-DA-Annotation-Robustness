#!/usr/bin/env python3
"""Threshold and per-donor operating-characteristic audits requested in review."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse, stats


ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "work/results"
MODEL = ROOT / "work/models/pc_a1e-4_conv/final_models.npz"
OUT = RES / "revision_audit"


def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    delta = float(a.mean() - b.mean())
    ci = stats.t.ppf(0.975, df) * se
    return delta, float(delta - ci), float(delta + ci)


def discovery_scores():
    z = np.load(RES / "pc_discovery_design.npz", allow_pickle=True)
    X = sparse.csr_matrix(
        (z["X_data"], z["X_indices"], z["X_indptr"]),
        shape=tuple(int(x) for x in z["X_shape"]),
    )
    targets = z["target_percentiles"].astype(np.float32)
    m = np.load(MODEL)
    cols = m["cols"].astype(np.int32)
    sa = (
        X[:, cols] @ m["coef_A"][: len(cols)]
        + targets @ m["coef_A"][len(cols) :]
        + float(m["intercept_A"][0])
    )
    sb = X[:, cols] @ m["coef_B"] + float(m["intercept_B"][0])
    return np.asarray(sa), np.asarray(sb), z


def discovery_threshold_audit():
    sa, sb, z = discovery_scores()
    donor = z["donor_ids"].astype(str)
    sublabel = z["author_sublabel"].astype(str)
    donor_file = RES / "pcfinal_discovery_donor_results_primary.csv"
    if not donor_file.exists():
        donor_file = RES / "discovery_donor_results_primary.csv"
    donor_meta = pd.read_csv(donor_file)
    diagnosis = donor_meta.set_index("donor")["diagnosis"].to_dict()
    da_like = np.isin(sublabel, ["neurons00", "neurons01"])
    resolved_non = np.isin(
        sublabel, ["neurons02", "neurons03", "neurons04", "neurons05"]
    )
    rows = []
    for threshold in np.arange(0.1, 0.91, 0.1):
        logit = np.log(threshold / (1 - threshold))
        pa = sa >= logit
        pb = sb >= logit
        donor_rows = []
        for d in sorted(set(donor)):
            mask = donor == d
            donor_rows.append(
                {
                    "donor": d,
                    "diagnosis": diagnosis[d],
                    "d": 100 * (pb[mask].mean() - pa[mask].mean()),
                }
            )
        dd = pd.DataFrame(donor_rows)
        delta, low, high = welch(
            dd.loc[dd.diagnosis == "PD", "d"],
            dd.loc[dd.diagnosis == "CTRL", "d"],
        )
        rows.append(
            {
                "probability_threshold": float(threshold),
                "A_DA_like_recall": float(pa[da_like].mean()),
                "A_resolved_nonDA_specificity": float((~pa[resolved_non]).mean()),
                "B_DA_like_recall": float(pb[da_like].mean()),
                "B_resolved_nonDA_specificity": float((~pb[resolved_non]).mean()),
                "Delta_pp": delta,
                "Delta_CI_low": low,
                "Delta_CI_high": high,
                "A_positive_fraction": float(pa.mean()),
                "B_positive_fraction": float(pb.mean()),
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "discovery_threshold_joint_metrics.csv", index=False)
    return out


def multiregion_donor_audit():
    z = np.load(RES / "pc_multiregion_design.npz", allow_pickle=True)
    X = sparse.csr_matrix(
        (z["X_data"], z["X_indices"], z["X_indptr"]),
        shape=tuple(int(x) for x in z["X_shape"]),
    )
    targets = z["target_percentiles"].astype(np.float32)
    m = np.load(MODEL)
    cols = m["cols"].astype(np.int32)
    sa = (
        X[:, cols] @ m["coef_A"][: len(cols)]
        + targets @ m["coef_A"][len(cols) :]
        + float(m["intercept_A"][0])
    )
    sb = X[:, cols] @ m["coef_B"] + float(m["intercept_B"][0])
    pa, pb = np.asarray(sa) >= 0, np.asarray(sb) >= 0
    donor = z["donor_id"].astype(str)
    disease = z["disease"].astype(str)
    author = z["author_cell_type"].astype(str)
    y = author == "Dopaminergic"
    rows = []
    for d in sorted(set(donor)):
        mask = donor == d
        yd = y[mask]
        rows.append(
            {
                "donor": d,
                "disease": disease[mask][0],
                "n_neurons": int(mask.sum()),
                "author_DA": int(yd.sum()),
                "author_nonDA": int((~yd).sum()),
                "A_recall": float(pa[mask][yd].mean()) if yd.any() else np.nan,
                "B_recall": float(pb[mask][yd].mean()) if yd.any() else np.nan,
                "A_specificity": float((~pa[mask][~yd]).mean()) if (~yd).any() else np.nan,
                "B_specificity": float((~pb[mask][~yd]).mean()) if (~yd).any() else np.nan,
                "A_score_median_DA": float(np.median(np.asarray(sa)[mask][yd])) if yd.any() else np.nan,
                "B_score_median_DA": float(np.median(np.asarray(sb)[mask][yd])) if yd.any() else np.nan,
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "multiregion_per_donor_operating_metrics.csv", index=False)
    summary = {}
    for disease_name in ["Parkinson disease", "normal"]:
        sub = out[out.disease == disease_name]
        summary[disease_name] = {
            "donors": int(len(sub)),
            "A_recall_median": float(sub.A_recall.median()),
            "A_recall_range": [float(sub.A_recall.min()), float(sub.A_recall.max())],
            "B_recall_median": float(sub.B_recall.median()),
            "B_recall_range": [float(sub.B_recall.min()), float(sub.B_recall.max())],
            "donors_A_recall_below_0.2": int((sub.A_recall < 0.2).sum()),
            "donors_B_recall_below_0.2": int((sub.B_recall < 0.2).sum()),
        }
    (OUT / "multiregion_per_donor_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return out, summary


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    threshold = discovery_threshold_audit()
    donor, summary = multiregion_donor_audit()
    print(threshold.to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
