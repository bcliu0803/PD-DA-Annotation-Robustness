#!/usr/bin/env python3
"""Derive within-batch PD/control protein effects from PXD037684 TMT tables."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "work/data/orthogonal/proteomics/PXD037684"
OUTDIR = ROOT / "work/results/proteomics"


def analyze_workbook(path, cohort):
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws = wb["ProteinTable"]
    rows = ws.iter_rows(values_only=True)
    header = list(next(rows))
    sample_cols = []
    for idx, label in enumerate(header):
        if not isinstance(label, str) or "Abundances (Grouped):" not in label:
            continue
        match = re.search(r":\s*(F\d+),\s*(\d+[A-Z]*)_(HC|PD|MP)$", label)
        if match and match.group(3) in {"HC", "PD"}:
            sample_cols.append((idx, match.group(1), match.group(3), label))

    records = []
    for row in rows:
        gene = row[3]
        if not isinstance(gene, str) or not gene.strip():
            continue
        gene = re.split(r"[;,]", gene)[0].strip()
        batches = {}
        for idx, batch, group, _ in sample_cols:
            value = row[idx]
            if isinstance(value, (int, float)) and value > 0 and math.isfinite(value):
                batches.setdefault(batch, []).append(np.log2(float(value)))
        normalized = {"HC": [], "PD": []}
        for batch in sorted(set(x[1] for x in sample_cols)):
            batch_values = [
                row[idx]
                for idx, b, _, _ in sample_cols
                if b == batch
                and isinstance(row[idx], (int, float))
                and row[idx] > 0
                and math.isfinite(row[idx])
            ]
            if len(batch_values) < 4:
                continue
            center = float(np.median(np.log2(np.asarray(batch_values, dtype=float))))
            for idx, b, group, _ in sample_cols:
                if b != batch:
                    continue
                value = row[idx]
                if isinstance(value, (int, float)) and value > 0 and math.isfinite(value):
                    normalized[group].append(float(np.log2(float(value)) - center))
        if len(normalized["HC"]) < 3 or len(normalized["PD"]) < 3:
            continue
        a = np.asarray(normalized["PD"], dtype=float)
        b = np.asarray(normalized["HC"], dtype=float)
        effect = float(a.mean() - b.mean())
        pvalue = float(stats.ttest_ind(a, b, equal_var=False).pvalue)
        records.append(
            {
                "cohort": cohort,
                "accession": str(row[0]),
                "gene": gene,
                "protein_log2FC_PD_vs_control": effect,
                "p_value": pvalue,
                "n_PD_channels": len(a),
                "n_control_channels": len(b),
                "mean_log2_abundance": float(np.mean(np.r_[a, b])),
            }
        )
    wb.close()
    frame = pd.DataFrame(records)
    frame["FDR_BH"] = multipletests(frame["p_value"], method="fdr_bh")[1]
    return frame


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    discovery = analyze_workbook(DATA / "mmc1.xlsx", "discovery")
    replication = analyze_workbook(DATA / "mmc4.xlsx", "replication")
    all_effects = pd.concat([discovery, replication], ignore_index=True)
    all_effects.to_csv(
        OUTDIR / "PXD037684_derived_protein_effects.csv.gz",
        index=False,
        compression="gzip",
    )

    # Gene-level summaries retain direction across protein groups without picking
    # the most convenient accession.
    gene = (
        all_effects.groupby(["cohort", "gene"], as_index=False)
        .agg(
            protein_groups=("accession", "size"),
            median_log2FC=("protein_log2FC_PD_vs_control", "median"),
            min_log2FC=("protein_log2FC_PD_vs_control", "min"),
            max_log2FC=("protein_log2FC_PD_vs_control", "max"),
            min_p=("p_value", "min"),
        )
    )
    gene.to_csv(
        OUTDIR / "PXD037684_derived_gene_effects.csv.gz",
        index=False,
        compression="gzip",
    )
    summary = {
        "discovery_protein_groups": int(len(discovery)),
        "discovery_unique_genes": int(discovery["gene"].nunique()),
        "discovery_channels_PD": int(discovery["n_PD_channels"].median()),
        "discovery_channels_control": int(discovery["n_control_channels"].median()),
        "discovery_FDR_0.05": int((discovery["FDR_BH"] < 0.05).sum()),
        "replication_protein_groups": int(len(replication)),
        "replication_unique_genes": int(replication["gene"].nunique()),
        "replication_channels_PD": int(replication["n_PD_channels"].median()),
        "replication_channels_control": int(replication["n_control_channels"].median()),
        "replication_FDR_0.05": int((replication["FDR_BH"] < 0.05).sum()),
    }
    (OUTDIR / "PXD037684_derived_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
