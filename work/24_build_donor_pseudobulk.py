#!/usr/bin/env python3
"""Aggregate substantia-nigra DA nuclei to donor-level raw count profiles."""

from __future__ import annotations

import json
import re
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp


ROOT = Path(__file__).resolve().parents[1]
H5AD = ROOT / "work/data/multiregion_pd_subset/multiregion_PD_SN_neurons_raw.h5ad"
OBS = ROOT / "work/data/multiregion_pd_subset/multiregion_PD_SN_neurons_obs.csv"
OUTDIR = ROOT / "work/data/pseudobulk"
OUT = OUTDIR / "multiregion_DA_donor_counts.npz"


def decode(value):
    return value.decode("utf-8", "replace") if isinstance(value, bytes) else str(value)


def categorical_values(group):
    categories = np.array([decode(x) for x in group["categories"][:]], dtype=object)
    codes = group["codes"][:]
    return np.where(codes >= 0, categories[np.maximum(codes, 0)], "").astype(str)


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    obs = pd.read_csv(OBS)
    with h5py.File(H5AD, "r") as handle:
        cell_type = categorical_values(handle["obs"]["cell_type"])
        disease = categorical_values(handle["obs"]["disease"])
        sex = categorical_values(handle["obs"]["sex"])
        age_raw = categorical_values(handle["obs"]["development_stage"])
        donor = categorical_values(handle["obs"]["donor_id"])
        if not np.array_equal(disease, obs["disease"].astype(str).to_numpy()):
            raise RuntimeError("obs CSV is not row-aligned with the H5AD file")

        feature_group = handle["var"]["feature_name"]
        categories = np.array(
            [decode(x) for x in feature_group["categories"][:]], dtype=object
        )
        codes = feature_group["codes"][:]
        symbols = np.where(codes >= 0, categories[np.maximum(codes, 0)], "").astype(str)
        feature_ids = np.array(
            [decode(x) for x in handle["var"]["_index"]["values"][:]], dtype=str
        )

        x = handle["X"]
        matrix = sp.csr_matrix(
            (
                np.asarray(x["data"][:], dtype=np.float64),
                np.asarray(x["indices"][:], dtype=np.int64),
                np.asarray(x["indptr"][:], dtype=np.int64),
            ),
            shape=(len(cell_type), len(symbols)),
        )

    is_da = cell_type == "dopaminergic neuron"
    if not np.all(matrix.data == np.round(matrix.data)):
        raise RuntimeError("The selected atlas layer is not an integer-count matrix")

    donors = sorted(set(donor[is_da]))
    donor_to_idx = {d: i for i, d in enumerate(donors)}
    row_idx = np.flatnonzero(is_da)
    da_matrix = matrix[row_idx]
    donor_idx = np.array([donor_to_idx[d] for d in donor[row_idx]], dtype=np.int64)
    donor_indicator = sp.csr_matrix(
        (np.ones(len(row_idx), dtype=np.float64), (donor_idx, np.arange(len(row_idx)))),
        shape=(len(donors), len(row_idx)),
    )
    pseudobulk = np.asarray((donor_indicator @ da_matrix).toarray(), dtype=np.int64)

    meta_rows = []
    for d in donors:
        mask = (donor == d) & is_da
        age_match = re.match(r"\s*(\d+)", str(age_raw[mask][0]))
        meta_rows.append(
            {
                "donor_id": d,
                "disease": disease[mask][0],
                "sex": sex[mask][0],
                "age_raw": age_raw[mask][0],
                "age": float(age_match.group(1)) if age_match else np.nan,
                "n_da_nuclei": int(mask.sum()),
                "total_counts": int(pseudobulk[donor_to_idx[d]].sum()),
            }
        )
    meta = pd.DataFrame(meta_rows).sort_values("donor_id").reset_index(drop=True)
    order = np.array([donor_to_idx[d] for d in meta["donor_id"]])
    pseudobulk = pseudobulk[order]
    meta.to_csv(OUTDIR / "multiregion_DA_donor_metadata.csv", index=False)
    np.savez_compressed(
        OUT,
        counts=pseudobulk,
        donors=meta["donor_id"].to_numpy(dtype=str),
        genes=symbols,
        feature_ids=feature_ids,
    )
    pd.DataFrame(
        pseudobulk,
        index=meta["donor_id"],
        columns=[f"{symbol}|{fid}" for symbol, fid in zip(symbols, feature_ids)],
    ).to_csv(OUTDIR / "multiregion_DA_donor_counts.tsv.gz", sep="\t", compression="gzip")
    summary = {
        "shape_donors_by_genes": list(pseudobulk.shape),
        "da_nuclei": int(is_da.sum()),
        "pd_donors": int((meta["disease"] == "Parkinson disease").sum()),
        "control_donors": int((meta["disease"] == "normal").sum()),
        "missing_exact_age": meta.loc[meta["age"].isna(), "donor_id"].tolist(),
        "min_da_nuclei": int(meta["n_da_nuclei"].min()),
        "median_da_nuclei": float(meta["n_da_nuclei"].median()),
        "duplicate_gene_symbols": int(
            pd.Series(symbols).duplicated(keep=False).sum()
        ),
    }
    (OUTDIR / "multiregion_DA_donor_counts_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
