#!/usr/bin/env python3
"""Quantify disease-group recall differences and their relation to depth."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats

try:
    import statsmodels.api as sm
except ImportError:
    sm = None


ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "work/results"
OUT = RES / "recall_bias"
SUB = ROOT / "work/data/multiregion_pd_subset/multiregion_PD_SN_neurons_raw.h5ad"
OBS = ROOT / "work/data/multiregion_pd_subset/multiregion_PD_SN_neurons_obs.csv"
DONOR = RES / "revision_audit/multiregion_per_donor_operating_metrics.csv"
DONOR_PRIMARY = RES / "multiregion_donor_results_primary.csv"


def welch_difference(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    delta = float(a.mean() - b.mean())
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = float(np.sqrt(va + vb))
    df = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    critical = float(stats.t.ppf(0.975, df))
    return {
        "pd_mean_pct": float(100 * a.mean()),
        "normal_mean_pct": float(100 * b.mean()),
        "difference_pd_minus_normal_pp": float(100 * delta),
        "se_pp": float(100 * se),
        "df": float(df),
        "ci95_pp": [
            float(100 * (delta - critical * se)),
            float(100 * (delta + critical * se)),
        ],
        "p_two_sided": float(2 * stats.t.sf(abs(delta / se), df)),
    }


def median_difference_bootstrap(a, b, rng, n_boot=20000):
    a, b = np.asarray(a, float), np.asarray(b, float)
    observed = float(np.median(a) - np.median(b))
    draws = np.empty(n_boot)
    for i in range(n_boot):
        draws[i] = np.median(rng.choice(a, len(a), replace=True)) - np.median(
            rng.choice(b, len(b), replace=True)
        )
    return {
        "pd_median_pct": float(100 * np.median(a)),
        "normal_median_pct": float(100 * np.median(b)),
        "difference_pd_minus_normal_pp": float(100 * observed),
        "bootstrap_ci95_pp": [
            float(100 * np.quantile(draws, 0.025)),
            float(100 * np.quantile(draws, 0.975)),
        ],
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    donor = pd.read_csv(DONOR)
    donor_primary = pd.read_csv(DONOR_PRIMARY)
    obs = pd.read_csv(OBS)
    author = obs["author_cell_type"].astype(str).to_numpy()
    donors_obs = obs["donor_id"].astype(str).to_numpy()
    with h5py.File(SUB, "r") as h:
        x = h["X"]
        matrix = sp.csr_matrix(
            (
                np.asarray(x["data"][:], dtype=np.float32),
                np.asarray(x["indices"][:], dtype=np.int32),
                np.asarray(x["indptr"][:], dtype=np.int64),
            ),
            shape=(len(obs), int(h["var"]["_index"]["values"].shape[0])),
        )
    library = np.asarray(matrix.sum(axis=1)).ravel()
    n_features = np.asarray((matrix > 0).sum(axis=1)).ravel()
    depth_rows = []
    for donor_id in sorted(set(donors_obs)):
        mask = (donors_obs == donor_id) & (author == "Dopaminergic")
        depth_rows.append(
            {
                "donor": donor_id,
                "author_DA_detected_depth_n": int(mask.sum()),
                "author_DA_median_umi": float(np.median(library[mask])),
                "author_DA_median_detected_genes": float(np.median(n_features[mask])),
            }
        )
    depth = pd.DataFrame(depth_rows)
    joined = donor.merge(depth, on="donor", how="left", validate="one_to_one")
    joined = joined.merge(
        donor_primary[["donor", "pA_pct", "pB_pct"]],
        on="donor",
        how="left",
        validate="one_to_one",
    )
    if joined["author_DA_median_umi"].isna().any():
        raise RuntimeError("Missing donor depth")
    joined["author_DA_pct_per_donor"] = (
        100 * joined["author_DA"] / joined["n_neurons"]
    )
    joined["log2_author_DA_median_umi"] = np.log2(
        joined["author_DA_median_umi"]
    )
    joined.to_csv(OUT / "donor_recall_depth_joined.csv", index=False)

    pdv = joined[joined["disease"] == "Parkinson disease"]
    nv = joined[joined["disease"] == "normal"]
    rng = np.random.default_rng(20261223)
    summary = {
        "n_pd_donors": int(len(pdv)),
        "n_normal_donors": int(len(nv)),
        "recall_definition": "A or B frozen-model positive calls among author Dopaminergic nuclei, calculated per donor.",
        "equal_weight_proportions": {},
        "recall_sd_pp": {},
        "mean_difference": {},
        "median_difference_bootstrap": {},
        "depth_relations": {},
    }
    for config in ("A", "B"):
        col = f"{config}_recall"
        a, b = pdv[col].to_numpy(), nv[col].to_numpy()
        summary["mean_difference"][config] = welch_difference(a, b)
        summary["median_difference_bootstrap"][config] = median_difference_bootstrap(
            a, b, rng
        )
        summary["recall_sd_pp"][config] = {
            "pd": float(100 * np.std(a, ddof=1)),
            "normal": float(100 * np.std(b, ddof=1)),
        }
    for metric, output in [
        ("author_DA_pct_per_donor", "atlas_author"),
        ("pA_pct", "model_A"),
        ("pB_pct", "model_B"),
    ]:
        summary["equal_weight_proportions"][output] = welch_difference(
            pdv[metric].to_numpy() / 100.0, nv[metric].to_numpy() / 100.0
        )
    for metric in ("author_DA_median_umi", "author_DA_median_detected_genes"):
        log_metric = "log2_" + metric if metric.endswith("umi") else metric
        for config in ("A", "B"):
            x = (
                joined["log2_author_DA_median_umi"]
                if metric.endswith("umi")
                else joined[metric]
            )
            rho, p = stats.spearmanr(x, joined[f"{config}_recall"])
            entry = {
                "spearman_rho": float(rho),
                "p_two_sided": float(p),
                "n_donors": int(len(joined)),
            }
            if sm is not None:
                design = pd.DataFrame(
                    {
                        "pd": joined["disease"].eq("Parkinson disease").astype(float),
                        "log2_author_DA_median_umi": joined[
                            "log2_author_DA_median_umi"
                        ],
                    }
                )
                design = sm.add_constant(design)
                fit = sm.OLS(joined[f"{config}_recall"], design).fit()
                ci = fit.conf_int().loc["pd"]
                entry["ols_disease_coefficient_pp_adjusted_for_log2_umi"] = float(
                    100 * fit.params["pd"]
                )
                entry["ols_disease_ci95_pp"] = [
                    float(100 * ci.iloc[0]),
                    float(100 * ci.iloc[1]),
                ]
                entry["ols_disease_p_two_sided"] = float(fit.pvalues["pd"])
                entry["ols_umi_slope_pp_per_doubling"] = float(
                    100 * fit.params["log2_author_DA_median_umi"]
                )
                entry["ols_r_squared"] = float(fit.rsquared)
                robust = fit.get_robustcov_results(cov_type="HC3")
                robust_ci = np.asarray(robust.conf_int())
                pd_position = list(design.columns).index("pd")
                entry["ols_hc3_disease_coefficient_pp"] = float(
                    100 * robust.params[pd_position]
                )
                entry["ols_hc3_disease_ci95_pp"] = [
                    float(100 * robust_ci[pd_position, 0]),
                    float(100 * robust_ci[pd_position, 1]),
                ]
                entry["ols_hc3_disease_p_two_sided"] = float(
                    robust.pvalues[pd_position]
                )
            summary["depth_relations"][f"{config}_{metric}"] = entry
    summary["umi_by_disease"] = {}
    for label, sub in [("Parkinson disease", pdv), ("normal", nv)]:
        summary["umi_by_disease"][label] = {
            "median_umi": float(sub["author_DA_median_umi"].median()),
            "iqr_umi": [
                float(sub["author_DA_median_umi"].quantile(0.25)),
                float(sub["author_DA_median_umi"].quantile(0.75)),
            ],
            "median_detected_genes": float(
                sub["author_DA_median_detected_genes"].median()
            ),
        }
    (OUT / "recall_disease_depth_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
