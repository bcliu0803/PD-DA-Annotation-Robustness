#!/usr/bin/env python3
"""Extract substantia-nigra PD/control neuronal raw-count subset from the
official 4.3M-nucleus H5AD into a smaller local H5AD."""
import json, os, time
import h5py
import numpy as np
import pandas as pd
from scipy import sparse
import anndata as ad

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "work", "data", "MultiRegion_PD_subsampled.h5ad")
OUTDIR = os.path.join(ROOT, "work", "data", "multiregion_pd_subset")
OUT = os.path.join(OUTDIR, "multiregion_PD_SN_neurons_raw.h5ad")
META_OUT = os.path.join(OUTDIR, "multiregion_PD_SN_neurons_obs.csv")


def dec(x):
    return np.array([v.decode() if isinstance(v, (bytes, np.bytes_)) else str(v) for v in x])


def obs_col(f, k):
    o = f["obs"][k]
    if isinstance(o, h5py.Group):
        cats = dec(o["categories"][:])
        return cats[o["codes"][:]]
    return o[:]


def var_col(f, k):
    o = f["raw/var"][k]
    if isinstance(o, h5py.Group):
        cats = dec(o["categories"][:])
        return cats[o["codes"][:]]
    return o[:]


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    started = time.time()
    with h5py.File(SRC, "r") as f:
        tissue = obs_col(f, "tissue")
        cell_type = obs_col(f, "cell_type")
        neuron = np.array(["neuron" in str(x).lower() for x in cell_type])
        selected = np.flatnonzero((tissue == "substantia nigra") & neuron).astype(np.int64)
        n = len(selected)
        print("selected", n, flush=True)
        columns = ["bpcells_name", "assay", "author_cell_type", "cell_type", "development_stage",
                   "disease", "donor_id", "is_primary_data", "region", "self_reported_ethnicity",
                   "sex", "suspension_type", "tissue", "tissue_type", "observation_joinid"]
        obs_data = {k: obs_col(f, k)[selected] for k in columns}
        obs = pd.DataFrame(obs_data)
        obs.index = pd.Index(obs.pop("bpcells_name").astype(str), name=None)
        # Preserve categorical columns compactly in the output H5AD.
        for k in ["assay", "author_cell_type", "cell_type", "development_stage", "disease",
                  "donor_id", "region", "self_reported_ethnicity", "sex", "suspension_type",
                  "tissue", "tissue_type"]:
            obs[k] = obs[k].astype("category")
        var_index = dec(f["raw/var/_index"][:]).astype(str)
        var = pd.DataFrame(index=pd.Index(var_index, name=None))
        var["feature_name"] = var_col(f, "feature_name").astype(str)
        var["feature_length"] = var_col(f, "feature_length")
        ip = f["raw/X/indptr"]
        starts = ip[selected]
        ends = ip[selected + 1]
        lengths = (ends - starts).astype(np.int64)
        total = int(lengths.sum())
        print("total nnz", total, "median/cell", float(np.median(lengths)), flush=True)
        indptr_out = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(lengths, out=indptr_out[1:])
        data_out = np.empty(total, dtype=np.float32)
        indices_out = np.empty(total, dtype=np.int32)
        d_data = f["raw/X/data"]
        d_indices = f["raw/X/indices"]
        for i in range(n):
            a, b = int(starts[i]), int(ends[i])
            j0, j1 = int(indptr_out[i]), int(indptr_out[i + 1])
            data_out[j0:j1] = d_data[a:b]
            indices_out[j0:j1] = d_indices[a:b]
            if (i + 1) % 5000 == 0:
                print(f" rows={i+1}/{n} elapsed={time.time()-started:.1f}s", flush=True)
    X = sparse.csr_matrix((data_out, indices_out, indptr_out), shape=(n, len(var)))
    print("read complete", time.time() - started, "min/max counts", float(data_out.min()), float(data_out.max()), flush=True)
    adata = ad.AnnData(X=X, obs=obs, var=var)
    adata.uns["source_dataset_id"] = "5fa72b3e-999e-4560-a105-391d109574da"
    adata.uns["subset_definition"] = "tissue == substantia nigra AND disease in {Parkinson disease, normal} AND cell_type contains neuron"
    adata.write_h5ad(OUT, compression="gzip")
    obs.to_csv(META_OUT)
    summary = {
        "source": SRC, "output": OUT, "n_cells": n, "n_genes": len(var), "nnz_raw": total,
        "disease_counts": obs.disease.value_counts().to_dict(),
        "cell_type_counts": obs.cell_type.value_counts().to_dict(),
        "author_cell_type_counts": obs.author_cell_type.value_counts().to_dict(),
        "n_donors": int(obs.donor_id.nunique()),
        "donor_disease": obs.groupby("donor_id", observed=True).disease.first().value_counts().to_dict(),
        "cells_per_donor_min_median_max": [int(obs.donor_id.value_counts().min()), float(obs.donor_id.value_counts().median()), int(obs.donor_id.value_counts().max())],
        "output_bytes": os.path.getsize(OUT), "seconds": round(time.time() - started, 1),
    }
    with open(os.path.join(OUTDIR, "subset_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print("DONE", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
