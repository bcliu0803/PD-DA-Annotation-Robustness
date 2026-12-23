#!/usr/bin/env python3
"""Compare the donor-level DA signature with PXD037684 protein effects."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[1]
MRNA = ROOT / "work/results/donor_signature/primary_PD_vs_control_age_sex_known_age.csv.gz"
PROTEIN = ROOT / "work/results/proteomics/PXD037684_derived_gene_effects.csv.gz"
OUTDIR = ROOT / "work/results/integration"


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    mrna = pd.read_csv(MRNA)
    protein = pd.read_csv(PROTEIN)
    merged = protein.merge(mrna, on="gene", how="inner")
    rows = []
    for cohort in ["discovery", "replication"]:
        x = merged[merged["cohort"] == cohort].copy()
        nominal = x[x["P.Value"] < 0.01]
        strong = x[(x["adj.P.Val"] < 0.05) & (x["logFC"].abs() >= 0.5)]
        rows.append(
            {
                "cohort": cohort,
                "genes_overlapping": int(len(x)),
                "spearman_all": float(
                    spearmanr(x["logFC"], x["median_log2FC"]).statistic
                ),
                "sign_concordance_all": float(
                    np.mean(np.sign(x["logFC"]) == np.sign(x["median_log2FC"]))
                ),
                "mrna_nominal_P01_genes": int(len(nominal)),
                "sign_concordance_mrna_nominal_P01": float(
                    np.mean(
                        np.sign(nominal["logFC"])
                        == np.sign(nominal["median_log2FC"])
                    )
                ),
                "mrna_strong_FDR05_effect05_genes": int(len(strong)),
                "strong_direction_concordant": int(
                    np.sum(
                        np.sign(strong["logFC"])
                        == np.sign(strong["median_log2FC"])
                    )
                ),
            }
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(OUTDIR / "mRNA_DA_vs_PXD037684_summary.csv", index=False)

    discovery = merged[merged["cohort"] == "discovery"].set_index("gene")
    replication = merged[merged["cohort"] == "replication"].set_index("gene")
    both = discovery[
        [
            "logFC",
            "adj.P.Val",
            "median_log2FC",
            "min_p",
        ]
    ].join(
        replication[
            ["median_log2FC", "min_p"]
        ],
        lsuffix="_discovery",
        rsuffix="_replication",
        how="inner",
    )
    both["mrna_direction"] = np.sign(both["logFC"])
    both["protein_direction_discovery"] = np.sign(both["median_log2FC_discovery"])
    both["protein_direction_replication"] = np.sign(
        both["median_log2FC_replication"]
    )
    both["both_protein_direction_match_mrna"] = (
        both["protein_direction_discovery"] == both["mrna_direction"]
    ) & (
        both["protein_direction_replication"] == both["mrna_direction"]
    )
    both.reset_index().to_csv(
        OUTDIR / "mRNA_DA_vs_PXD037684_gene_level.csv.gz",
        index=False,
        compression="gzip",
    )
    summary_json = {
        "cohorts": rows,
        "genes_measured_in_discovery_and_replication": int(len(both)),
        "both_protein_cohorts_same_direction_as_mRNA": int(
            both["both_protein_direction_match_mrna"].sum()
        ),
        "expected_by_chance_if_independent": float(len(both) * 0.25),
    }
    (OUTDIR / "mRNA_DA_vs_PXD037684_summary.json").write_text(
        json.dumps(summary_json, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary_json, indent=2))


if __name__ == "__main__":
    main()
