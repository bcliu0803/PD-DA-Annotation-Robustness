#!/usr/bin/env python3
"""Audit donor-level nested recall against raw-count quality metrics."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "work/results"
MODEL = ROOT / "work/models/nested_reference_validation_v1"
OUT = RES / "nested_validation"
DA = ROOT / "work/data/reference/GSE178265_DA.stable.h5ad"
TARGETS = ["TH", "SLC6A3", "DDC", "SLC18A2"]



def decode(values):
    return np.array(
        [v.decode() if isinstance(v, (bytes, np.bytes_)) else str(v) for v in values],
        dtype=object,
    )


def obs_values(handle, column):
    node = handle[f"obs/{column}"]
    if isinstance(node, h5py.Group):
        categories = decode(node["categories"][:])
        return categories[node["codes"][:]]
    return decode(node[:])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with np.load(RES / "reference_gene_stats.npz", allow_pickle=True) as stats:
        donor_order = decode(stats["donors"])
    rows = []
    with h5py.File(DA, "r") as handle:
        gene_categories = decode(handle["var/feature_name/categories"][:])
        genes = gene_categories[handle["var/feature_name/codes"][:]]
        target_idx = [int(np.where(genes == target)[0][0]) for target in TARGETS]
        donor = obs_values(handle, "donor_id").astype(str)
        metadata = {
            name: obs_values(handle, name).astype(str)
            for name in [
                "assay",
                "sex",
                "development_stage",
                "author_FACS_Classification",
                "author_Donor_PMI",
                "author_Cause_of_Death",
                "disease",
            ]
        }
        indptr = handle["X/indptr"][:]
        data_ds, indices_ds = handle["X/data"], handle["X/indices"]
        for donor_index, donor_id in enumerate(donor_order):
            cells = np.flatnonzero(donor == donor_id)
            umi = np.zeros(len(cells), dtype=np.float64)
            detected = np.zeros(len(cells), dtype=np.int32)
            marker_counts = np.zeros((len(cells), 4), dtype=np.float32)
            for local, cell in enumerate(cells):
                start, stop = int(indptr[cell]), int(indptr[cell + 1])
                indices = indices_ds[start:stop].astype(np.int64, copy=False)
                values = data_ds[start:stop].astype(np.float32, copy=False)
                umi[local] = values.sum()
                detected[local] = len(values)
                lookup = dict(zip(indices.tolist(), values.tolist()))
                for marker_no, gene_index in enumerate(target_idx):
                    marker_counts[local, marker_no] = lookup.get(gene_index, 0.0)
            nested = np.load(MODEL / f"fold_{donor_index}.npz")
            labels = nested["labels"]
            assert len(cells) == int(labels.sum())
            recall_a = float(np.mean(nested["nested_A"][labels == 1] >= 0))
            recall_b = float(np.mean(nested["nested_B"][labels == 1] >= 0))
            row = {
                "program_fold": donor_index,
                "one_based_fold": donor_index + 1,
                "donor_id": donor_id,
                "n_author_DA": int(len(cells)),
                "nested_recall_A": recall_a,
                "nested_recall_B": recall_b,
                "missed_A": int((nested["nested_A"][labels == 1] < 0).sum()),
                "missed_B": int((nested["nested_B"][labels == 1] < 0).sum()),
                "median_umi": float(np.median(umi)),
                "median_detected_genes": float(np.median(detected)),
            }
            for marker_no, marker in enumerate(TARGETS):
                row[f"median_count_{marker}"] = float(
                    np.median(marker_counts[:, marker_no])
                )
                row[f"detected_pct_{marker}"] = float(
                    100 * np.mean(marker_counts[:, marker_no] > 0)
                )
            for name, values in metadata.items():
                unique = sorted(set(values[cells].tolist()))
                row[name] = "; ".join(unique)
            rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "fold7_donor_quality_audit.csv", index=False)
    fold7 = table[table.program_fold == 6].iloc[0]
    others = table[table.program_fold != 6]
    summary = {
        "fold7": fold7.to_dict(),
        "other_donors_range": {
            column: [float(others[column].min()), float(others[column].max())]
            for column in [
                "nested_recall_A",
                "nested_recall_B",
                "median_umi",
                "median_detected_genes",
                "detected_pct_TH",
                "detected_pct_SLC6A3",
                "detected_pct_DDC",
                "detected_pct_SLC18A2",
            ]
        },
        "batch_metadata": (
            "The public reference H5AD does not contain an explicit sequencing-batch field; "
            "assay, sex, age stage, FACS classification, PMI, cause of death, and diagnosis "
            "were inspected instead."
        ),
    }
    (OUT / "fold7_donor_quality_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(table.to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
