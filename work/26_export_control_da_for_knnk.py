#!/usr/bin/env python3
"""Export control DA raw counts as Matrix Market input for scTenifoldKnk."""

from __future__ import annotations

import gzip
import json
import os
import shutil
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp


ROOT = Path(__file__).resolve().parents[1]
H5AD = ROOT / "work/data/multiregion_pd_subset/multiregion_PD_SN_neurons_raw.h5ad"
OBS = ROOT / "work/data/multiregion_pd_subset/multiregion_PD_SN_neurons_obs.csv"
OUTDIR = ROOT / "work/data/scTenifoldKnk/control_DA"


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
        donor = categorical_values(handle["obs"]["donor_id"])
        observation_group = handle["obs"]["observation_joinid"]
        observation_values = (
            observation_group["values"][:]
            if isinstance(observation_group, h5py.Group)
            else observation_group[:]
        )
        observation_id = np.array(
            [decode(x) for x in observation_values], dtype=str
        )
        feature_group = handle["var"]["feature_name"]
        categories = np.array(
            [decode(x) for x in feature_group["categories"][:]], dtype=object
        )
        codes = feature_group["codes"][:]
        symbols = np.where(codes >= 0, categories[np.maximum(codes, 0)], "").astype(str)
        x = handle["X"]
        matrix = sp.csr_matrix(
            (
                np.asarray(x["data"][:], dtype=np.int32),
                np.asarray(x["indices"][:], dtype=np.int32),
                np.asarray(x["indptr"][:], dtype=np.int64),
            ),
            shape=(len(cell_type), len(symbols)),
        )
    keep_cells = (cell_type == "dopaminergic neuron") & (disease == "normal")
    selected = matrix[keep_cells].T.tocsr()
    symbols = symbols.astype(object)
    if not np.array_equal(disease, obs["disease"].astype(str).to_numpy()):
        raise RuntimeError("obs CSV and H5AD are not aligned")

    (OUTDIR / "genes.txt").write_text("\n".join(symbols) + "\n", encoding="utf-8")
    cell_meta = pd.DataFrame(
        {
            "cell_id": observation_id[keep_cells],
            "donor_id": donor[keep_cells],
        }
    )
    cell_meta.to_csv(OUTDIR / "cells.csv", index=False)

    mtx = OUTDIR / "counts_genes_by_cells.mtx"
    with open(mtx, "wb") as handle:
        scipy.io.mmwrite(handle, selected, field="integer", symmetry="general")
    gz = OUTDIR / "counts_genes_by_cells.mtx.gz"
    with open(mtx, "rb") as src, gzip.open(gz, "wb", compresslevel=6) as dst:
        shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)
    os.remove(mtx)
    summary = {
        "genes": int(selected.shape[0]),
        "cells": int(selected.shape[1]),
        "nonzero_entries": int(selected.nnz),
        "counts_min": int(selected.data.min()),
        "counts_max": int(selected.data.max()),
        "matrix_bytes_gz": int(gz.stat().st_size),
    }
    (OUTDIR / "export_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
