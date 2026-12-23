#!/usr/bin/env python3
"""Post hoc Welch equivalence benchmark on the donor-level contrast change."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as tdist


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "work/results"
OUTDIR = RESULTS / "benchmark"


def welch_from_donors(path):
    d = pd.read_csv(path)
    # Do not rely on the legacy d column: older comparator files used mixed
    # orientations. Recompute the manuscript convention directly as B-A.
    pd_ = (
        d.loc[d["diagnosis"] == "PD", "pB"].to_numpy(float)
        - d.loc[d["diagnosis"] == "PD", "pA"].to_numpy(float)
    )
    ct = (
        d.loc[d["diagnosis"] == "CTRL", "pB"].to_numpy(float)
        - d.loc[d["diagnosis"] == "CTRL", "pA"].to_numpy(float)
    )
    delta = pd_.mean() - ct.mean()
    va, vb = pd_.var(ddof=1) / len(pd_), ct.var(ddof=1) / len(ct)
    se = np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va**2 / (len(pd_) - 1) + vb**2 / (len(ct) - 1))
    return {
        "estimate_pp": float(delta),
        "se_pp": float(se),
        "df": float(df),
        "n_pd_donors": int(len(pd_)),
        "n_control_donors": int(len(ct)),
    }


def add_tost(row, margins=(1.0, 2.0, 3.0)):
    critical95 = float(tdist.ppf(0.975, row["df"]))
    critical90 = float(tdist.ppf(0.95, row["df"]))
    row["ci95_welch_low"] = row["estimate_pp"] - critical95 * row["se_pp"]
    row["ci95_welch_high"] = row["estimate_pp"] + critical95 * row["se_pp"]
    row["ci90_welch_low"] = row["estimate_pp"] - critical90 * row["se_pp"]
    row["ci90_welch_high"] = row["estimate_pp"] + critical90 * row["se_pp"]
    for margin in margins:
        lower_t = (row["estimate_pp"] + margin) / row["se_pp"]
        upper_t = (margin - row["estimate_pp"]) / row["se_pp"]
        p_lower = float(tdist.sf(lower_t, row["df"]))
        p_upper = float(tdist.sf(upper_t, row["df"]))
        row[f"lower_test_t_margin{margin:g}"] = float(lower_t)
        row[f"upper_test_t_margin{margin:g}"] = float(upper_t)
        row[f"p_tost_margin{margin:g}"] = max(p_lower, p_upper)
        row[f"equivalent_margin{margin:g}"] = max(p_lower, p_upper) < 0.05
    return row


def bh_adjust(pvalues):
    """Benjamini-Hochberg adjusted P values (FDR q values)."""
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    ranked = p[order]
    adjusted = ranked * len(p) / np.arange(1, len(p) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0, 1)
    out = np.empty_like(adjusted)
    out[order] = adjusted
    return out


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    rows = []

    primary = json.loads((RESULTS / "pcfinal_discovery_primary_results.json").read_text())
    item = primary["methods"]["primary_logit_0"]["d_change_primary_Delta_pp"]
    rows.append(
        {
            "analysis": "discovery_logistic_primary",
            "family": "Logistic paired ablation",
            "cohort": "GSE243639 discovery",
            "estimate_pp": item["difference_PD_minus_CTRL"],
            "se_pp": item["Welch_SE"],
            "df": item["Welch_df"],
            "n_pd_donors": item["n_PD_donors"],
            "n_control_donors": item["n_CTRL_donors"],
        }
    )

    robustness = json.loads((RESULTS / "pcfinal_discovery_robustness.json").read_text())
    for name, item in [
        ("discovery_specificity95", robustness["primary"]),
        ("discovery_specificity99", robustness["primary"]),
    ]:
        if name.endswith("95"):
            item = json.loads(
                (RESULTS / "pcfinal_discovery_robustness.json").read_text()
            )["primary"]
    # Specificity models are in their own primary JSON.
    for method, label in [
        ("specificity_95_pooled", "discovery_specificity95_logistic"),
        ("specificity_99_pooled", "discovery_specificity99_logistic"),
    ]:
        item = primary["methods"][method]["d_change_primary_Delta_pp"]
        rows.append(
            {
                "analysis": label,
                "family": "Logistic threshold sensitivity",
                "cohort": "GSE243639 discovery",
                "estimate_pp": item["difference_PD_minus_CTRL"],
                "se_pp": item["Welch_SE"],
                "df": item["Welch_df"],
                "n_pd_donors": item["n_PD_donors"],
                "n_control_donors": item["n_CTRL_donors"],
            }
        )

    item = robustness["N_ge_50_only"]
    rows.append(
        {
            "analysis": "discovery_min50_nuclei_logistic",
            "family": "Logistic donor-size sensitivity",
            "cohort": "GSE243639 discovery",
            "estimate_pp": item["Delta"],
            "se_pp": item["SE"],
            "df": item["df"],
            "n_pd_donors": robustness["N_ge_50_donor_counts"]["PD"],
            "n_control_donors": robustness["N_ge_50_donor_counts"]["CTRL"],
        }
    )

    multi = json.loads((RESULTS / "multiregion_results.json").read_text())
    item = multi["PD_vs_normal"]["Delta_pp"]
    rows.append(
        {
            "analysis": "independent_multiregion_logistic",
            "family": "Logistic paired ablation",
            "cohort": "Independent multi-region atlas",
            "estimate_pp": item["difference_PD_minus_normal"],
            "se_pp": item["SE"],
            "df": item["df"],
            "n_pd_donors": item["n_PD"],
            "n_control_donors": item["n_normal"],
        }
    )

    external = json.loads((RESULTS / "pcfinal_external_results.json").read_text())
    item = external["PD_vs_CTRL"]["Delta_pp"]
    rows.append(
        {
            "analysis": "external_GSE329625_logistic",
            "family": "Logistic transport stress test",
            "cohort": "GSE329625 Smart-seq",
            "estimate_pp": item["difference_PD_minus_CTRL"],
            "se_pp": item["SE"],
            "df": item["df"],
            "n_pd_donors": item["n_PD"],
            "n_control_donors": item["n_CTRL"],
        }
    )

    for label, filename in [
        ("SingleR", "singler_donor_results.csv"),
        ("Seurat anchor transfer", "seurat_donor_results.csv"),
        ("scmap-cell", "scmap_donor_results.csv"),
        ("Random forest", "randomforest_donor_results.csv"),
    ]:
        path = RESULTS / filename
        if path.exists():
            item = welch_from_donors(path)
            rows.append(
                {
                    "analysis": f"discovery_{label.lower().replace(' ', '_')}",
                    "family": label,
                    "cohort": "GSE243639 discovery",
                    **item,
                }
            )

    out = pd.DataFrame(rows)
    out = out.apply(add_tost, axis=1)
    out["is_primary_discovery_logistic"] = out["analysis"].eq(
        "discovery_logistic_primary"
    )
    out["q_tost_margin2_fdr"] = np.nan
    secondary = ~out["is_primary_discovery_logistic"]
    out.loc[secondary, "q_tost_margin2_fdr"] = bh_adjust(
        out.loc[secondary, "p_tost_margin2"]
    )
    out.to_csv(OUTDIR / "TOST_equivalence_benchmark.csv", index=False)
    summary = {
        "margin_pp": 2.0,
        "method": "Welch two one-sided tests on donor-level Delta",
        "analysis_scope": (
            "Post hoc equivalence benchmark. Margins and equivalence analyses were "
            "formalized after the primary contrast results were known; this is not "
            "a prospectively registered confirmatory analysis."
        ),
        "fdr_family": (
            "Benjamini-Hochberg q values at the +/-2-point margin cover the nine "
            "non-primary results in the benchmark table: independent validation, "
            "specificity-95, specificity-99, >=50-nucleus sensitivity, SingleR, "
            "Seurat transfer, scmap-cell, random forest, and Smart-seq transport. "
            "The primary discovery logistic P value is reported without q."
        ),
        "results": out[
            [
                "analysis",
                "family",
                "cohort",
                "estimate_pp",
                "se_pp",
                "df",
                "ci95_welch_low",
                "ci95_welch_high",
                "ci90_welch_low",
                "ci90_welch_high",
                "p_tost_margin1",
                "equivalent_margin1",
                "p_tost_margin2",
                "equivalent_margin2",
                "q_tost_margin2_fdr",
                "p_tost_margin3",
                "equivalent_margin3",
            ]
        ].to_dict("records"),
    }
    (OUTDIR / "TOST_equivalence_benchmark.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        out[
            [
                "analysis",
                "estimate_pp",
                "ci95_welch_low",
                "ci95_welch_high",
                "p_tost_margin2",
                "q_tost_margin2_fdr",
                "equivalent_margin1",
                "equivalent_margin2",
                "equivalent_margin3",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
