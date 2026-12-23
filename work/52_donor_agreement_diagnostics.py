#!/usr/bin/env python3
"""Donor-level kappa and DA-positive Jaccard diagnostics for Figure 8."""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.metrics import cohen_kappa_score


ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "work/results"
OUT = RES / "donor_agreement"


def logistic_calls():
    z = np.load(RES / "pc_discovery_design.npz", allow_pickle=True)
    x = sp.csr_matrix(
        (z["X_data"], z["X_indices"], z["X_indptr"]),
        shape=tuple(int(v) for v in z["X_shape"]),
    )
    t = z["target_percentiles"].astype(np.float32)
    model = np.load(ROOT / "work/models/pc_a1e-4_conv/final_models.npz")
    cols = model["cols"].astype(np.int32)
    a = np.asarray(
        x[:, cols] @ model["coef_A"][: len(cols)]
        + t @ model["coef_A"][len(cols) :]
        + float(model["intercept_A"][0])
    ) >= 0
    b = np.asarray(
        x[:, cols] @ model["coef_B"] + float(model["intercept_B"][0])
    ) >= 0
    return a, b, z["donor_ids"].astype(str)


def q(values):
    values = np.asarray(values, float)
    return [float(np.quantile(values, 0.25)), float(np.quantile(values, 0.75))]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    la, lb, donors = logistic_calls()
    calls = {"Logistic A": la, "Logistic B": lb}
    for prefix, name, label_col in [
        ("singler", "SingleR", "pruned_label"),
        ("seurat", "Seurat", "predicted.id"),
        ("scmap", "scmap-cell", "label"),
        ("randomforest", "Random forest", "label"),
    ]:
        for config in ("A", "B"):
            d = pd.read_csv(RES / f"{prefix}_{config}_discovery.csv")
            calls[f"{name} {config}"] = d[label_col].astype(str).eq("DA").to_numpy()

    names = [
        "Logistic A",
        "Logistic B",
        "SingleR A",
        "SingleR B",
        "Seurat A",
        "Seurat B",
        "scmap-cell A",
        "scmap-cell B",
        "Random forest A",
        "Random forest B",
    ]
    pair_rows = []
    detail_rows = []
    for left, right in combinations(names, 2):
        a, b = calls[left], calls[right]
        both_classes = bool(
            a.any() and (~a).any() and b.any() and (~b).any()
        )
        pooled_kappa = (
            float(cohen_kappa_score(a, b, labels=[False, True]))
            if both_classes
            else np.nan
        )
        pooled_agreement = float(np.mean(a == b))
        is_within = left[:-2] == right[:-2] and {left[-1], right[-1]} == {"A", "B"}
        pair_rows.append(
            {
                "pair": f"{left} vs {right}",
                "left": left,
                "right": right,
                "comparison_type": "same_algorithm_A_vs_B"
                if is_within
                else "between_algorithms",
                "pooled_kappa": pooled_kappa,
                "pooled_raw_agreement": pooled_agreement,
            }
        )
        for donor in sorted(set(donors)):
            mask = donors == donor
            ad, bd = a[mask], b[mask]
            valid_kappa = bool(
                ad.any() and (~ad).any() and bd.any() and (~bd).any()
            )
            if valid_kappa:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UndefinedMetricWarning)
                    kappa = float(cohen_kappa_score(ad, bd, labels=[False, True]))
                reason = ""
            else:
                kappa = np.nan
                reasons = []
                if not ad.any():
                    reasons.append("left_all_negative")
                if not (~ad).any():
                    reasons.append("left_all_positive")
                if not bd.any():
                    reasons.append("right_all_negative")
                if not (~bd).any():
                    reasons.append("right_all_positive")
                reason = "+".join(reasons)
            intersection = int((ad & bd).sum())
            union = int((ad | bd).sum())
            both_negative = union == 0
            jaccard = intersection / union if union else np.nan
            detail_rows.append(
                {
                    "pair": f"{left} vs {right}",
                    "comparison_type": pair_rows[-1]["comparison_type"],
                    "donor": donor,
                    "n_nuclei": int(mask.sum()),
                    "left_positive": int(ad.sum()),
                    "right_positive": int(bd.sum()),
                    "both_positive": intersection,
                    "union_positive": union,
                    "jaccard": jaccard,
                    "both_negative": both_negative,
                    "kappa": kappa,
                    "kappa_valid": valid_kappa,
                    "kappa_undefined_reason": reason,
                }
            )

    pairs = pd.DataFrame(pair_rows)
    details = pd.DataFrame(detail_rows)
    pair_summary = []
    for _, pair in pairs.iterrows():
        sub = details[details["pair"] == pair["pair"]]
        kv = sub["kappa"].dropna().to_numpy()
        jv = sub["jaccard"].dropna().to_numpy()
        pair_summary.append(
            {
                "pair": pair["pair"],
                "left": pair["left"],
                "right": pair["right"],
                "comparison_type": pair["comparison_type"],
                "pooled_kappa": pair["pooled_kappa"],
                "pooled_raw_agreement": pair["pooled_raw_agreement"],
                "donor_kappa_median": float(np.median(kv)) if len(kv) else np.nan,
                "donor_kappa_q1": q(kv)[0] if len(kv) else np.nan,
                "donor_kappa_q3": q(kv)[1] if len(kv) else np.nan,
                "kappa_valid_donors": int(len(kv)),
                "kappa_undefined_donors": int((~sub["kappa_valid"]).sum()),
                "jaccard_median": float(np.median(jv)) if len(jv) else np.nan,
                "jaccard_q1": q(jv)[0] if len(jv) else np.nan,
                "jaccard_q3": q(jv)[1] if len(jv) else np.nan,
                "jaccard_valid_donors": int(len(jv)),
                "jaccard_both_negative_donors": int(sub["both_negative"].sum()),
            }
        )
    pair_summary = pd.DataFrame(pair_summary)
    pairs.to_csv(OUT / "pairwise_pooled_agreement.csv", index=False)
    details.to_csv(OUT / "pairwise_donor_agreement_detail.csv", index=False)
    pair_summary.to_csv(OUT / "pairwise_donor_agreement_summary.csv", index=False)

    compact_rows = []
    within = pair_summary[pair_summary["comparison_type"] == "same_algorithm_A_vs_B"]
    for _, row in within.iterrows():
        compact_rows.append(
            {
                "comparison_group": "Same algorithm, A vs B",
                "comparison": f"{row['left'][:-2]} A vs B",
                "n_pairs": 1,
                "pooled_kappa_or_range": f"{row['pooled_kappa']:.3f}",
                "donor_kappa_median": row["donor_kappa_median"],
                "donor_kappa_q1": row["donor_kappa_q1"],
                "donor_kappa_q3": row["donor_kappa_q3"],
                "kappa_valid_estimates": row["kappa_valid_donors"],
                "kappa_total_estimates": 29,
                "kappa_undefined": row["kappa_undefined_donors"],
                "jaccard_median": row["jaccard_median"],
                "jaccard_q1": row["jaccard_q1"],
                "jaccard_q3": row["jaccard_q3"],
                "jaccard_valid_estimates": row["jaccard_valid_donors"],
                "jaccard_both_negative": row["jaccard_both_negative_donors"],
                "jaccard_total_estimates": 29,
            }
        )
    cross = pair_summary[pair_summary["comparison_type"] == "between_algorithms"]
    cross_detail = details[details["comparison_type"] == "between_algorithms"]
    kv = cross_detail["kappa"].dropna().to_numpy()
    jv = cross_detail["jaccard"].dropna().to_numpy()
    compact_rows.append(
        {
            "comparison_group": "Between algorithms, pooled",
            "comparison": "All 40 cross-algorithm pairs",
            "n_pairs": 40,
            "pooled_kappa_or_range": (
                f"{cross['pooled_kappa'].min():.3f}-{cross['pooled_kappa'].max():.3f}"
            ),
            "donor_kappa_median": float(np.median(kv)),
            "donor_kappa_q1": q(kv)[0],
            "donor_kappa_q3": q(kv)[1],
            "kappa_valid_estimates": int(len(kv)),
            "kappa_total_estimates": int(len(cross_detail)),
            "kappa_undefined": int((~cross_detail["kappa_valid"]).sum()),
            "jaccard_median": float(np.median(jv)),
            "jaccard_q1": q(jv)[0],
            "jaccard_q3": q(jv)[1],
            "jaccard_valid_estimates": int(len(jv)),
            "jaccard_both_negative": int(cross_detail["both_negative"].sum()),
            "jaccard_total_estimates": int(len(cross_detail)),
        }
    )
    compact = pd.DataFrame(compact_rows)
    compact.to_csv(OUT / "donor_agreement_reporting_table.csv", index=False)
    summary = {
        "definition_kappa": (
            "Unweighted Cohen's kappa per donor and call-vector pair; valid only "
            "when each call vector contains at least one positive and one negative."
        ),
        "definition_jaccard": "Both-positive calls divided by union-positive calls.",
        "both_negative": (
            "Union is zero. Jaccard is undefined and reported separately rather "
            "than assigned 0 or 1."
        ),
        "n_donors": int(len(set(donors))),
        "n_pairs": int(len(pairs)),
        "reporting_rows": compact.to_dict("records"),
    }
    (OUT / "donor_agreement_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(compact.to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
