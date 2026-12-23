#!/usr/bin/env python3
"""Summarize virtual-KO stability and L1000FWD triage evidence."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[1]
KO = ROOT / "work/results/scTenifoldKnk"
DRUG = ROOT / "work/results/virtual_drug_screen"
OUT = ROOT / "work/results/advanced_enhancement_summary.json"


def top_overlap(frame, column, n):
    a = set(frame.sort_values(f"{column}_seed1", ascending=False).head(n)["TF"])
    b = set(frame.sort_values(f"{column}_seed2", ascending=False).head(n)["TF"])
    return {"n": n, "overlap": len(a & b), "shared": sorted(a & b)}


def main():
    s1 = pd.read_csv(KO / "production_TF_virtual_KO_scores_seed1.csv")
    s2 = pd.read_csv(KO / "production_TF_virtual_KO_scores_seed2.csv")
    pair = s1.merge(s2, on="TF", suffixes=("_seed1", "_seed2"))
    stability = {}
    for column in [
        "pearson_signed_vs_PD_t",
        "pearson_TF_specific_signed_vs_PD_t",
        "pearson_TF_specific_direction_vs_PD_t",
        "PD_top10pct_direction_concordance",
        "median_virtual_perturbation_distance",
    ]:
        stability[column] = {
            "spearman_seed1_vs_seed2": float(
                spearmanr(
                    pair[f"{column}_seed1"], pair[f"{column}_seed2"]
                ).statistic
            ),
            "sign_agreement": float(
                np.mean(
                    np.sign(pair[f"{column}_seed1"])
                    == np.sign(pair[f"{column}_seed2"])
                )
            ),
        }
    stability["top10_overlap"] = {
        column: top_overlap(
            pair,
            column,
            10,
        )
        for column in [
            "pearson_signed_vs_PD_t",
            "pearson_TF_specific_signed_vs_PD_t",
            "pearson_TF_specific_direction_vs_PD_t",
        ]
    }
    drug = pd.read_csv(DRUG / "l1000fwd_candidate_aggregation.csv")
    drug_summary = json.loads((DRUG / "summary.json").read_text(encoding="utf-8"))
    repeated = drug[drug["queries_in_top50"] == 4].copy()
    repeated = repeated.sort_values("best_combined").to_dict("records")
    result = {
        "virtual_knockout": {
            "network_genes": 4252,
            "control_DA_nuclei_after_qc": 3542,
            "perturbed_TFs": 337,
            "seeds": [1, 2],
            "stability": stability,
            "interpretation": (
                "Direction scores are derived from WT expression correlations and are "
                "invariant to network seed; they are not independent network validation. "
                "TF-specific weighted network responses are moderately seed-stable, but "
                "the top-10 overlap was low and gene-label permutation p-values were "
                "inflated by the shared knockout response."
            ),
        },
        "virtual_drug_screen": {
            "method": "L1000FWD academic signature search",
            "queries": drug_summary["runs"],
            "any_q_below_0.05": drug_summary["perturbagens_with_any_q_lt_0.05"],
            "unique_perturbagens_in_any_top50": drug_summary[
                "unique_perturbagens_in_any_top50"
            ],
            "perturbagens_in_all_four_top50": len(repeated),
            "repeated_top50_perturbagens": repeated,
            "interpretation": (
                "No perturbagen passed q<0.05. Repeated top-50 compounds are "
                "hypothesis-generating only and were profiled mainly in non-neuronal "
                "cell lines; this does not meet the gate for structural docking."
            ),
        },
        "molecular_docking": {
            "executed": False,
            "reason": (
                "Neither a stable, externally validated TF target nor a drug signature "
                "with q<0.05 was obtained. Docking arbitrary top-ranked compounds to "
                "broadly ligandable proteins would add a false veneer of mechanism."
            ),
        },
    }
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()
