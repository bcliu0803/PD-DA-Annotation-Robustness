#!/usr/bin/env python3
"""Scan the 8 control donors in the two CELLxGENE neuron H5ADs and compute
per-donor gene detection and total-count statistics without loading all cells."""
import json
import os
import sys
import time
import h5py
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF = os.path.join(ROOT, "work", "data", "reference")
OUT = os.path.join(ROOT, "work", "results")
os.makedirs(OUT, exist_ok=True)

FILES = [
    ("DA", os.path.join(REF, "GSE178265_DA.stable.h5ad")),
    ("nonDA", os.path.join(REF, "GSE178265_nonDA.stable.h5ad")),
]


def decode(values):
    return np.array([v.decode() if isinstance(v, (bytes, np.bytes_)) else str(v) for v in values])


def main():
    started = time.time()
    with h5py.File(FILES[0][1], "r") as f:
        categories = decode(f["var/feature_name/categories"][:])
        names = categories[f["var/feature_name/codes"][:]]
    genes = names.astype(object)
    n_genes = len(genes)

    stats = {}
    for class_name, path in FILES:
        with h5py.File(path, "r") as f:
            donor_cats = decode(f["obs/donor_id/categories"][:])
            donor_codes = f["obs/donor_id/codes"][:]
            disease_cats = decode(f["obs/disease/categories"][:])
            disease_codes = f["obs/disease/codes"][:]
            control_mask = np.array([disease_cats[c] == "normal" for c in disease_codes])
            control_donors = [d for d in donor_cats if np.any(control_mask & (donor_cats[donor_codes] == d))]

            detect = {d: np.zeros(n_genes, dtype=np.int32) for d in control_donors}
            total = {d: np.zeros(n_genes, dtype=np.float64) for d in control_donors}
            n_cells = {d: 0 for d in control_donors}

            indptr = f["X/indptr"][:]
            data_ds = f["X/data"]
            ind_ds = f["X/indices"]
            for d in control_donors:
                idx = np.where(control_mask & (donor_cats[donor_codes] == d))[0]
                if len(idx) == 0:
                    continue
                n_cells[d] = int(len(idx))
                # donor blocks are contiguous in these files; use only the min..max span
                lo, hi = int(idx.min()), int(idx.max()) + 1
                if hi - lo != len(idx):
                    raise RuntimeError(f"non-contiguous donor block for {class_name} {d}")
                cursor = lo
                while cursor < hi:
                    stop = min(hi, cursor + 4000)
                    a = int(indptr[cursor])
                    b = int(indptr[stop])
                    ind = ind_ds[a:b].astype(np.int32, copy=False)
                    dat = data_ds[a:b].astype(np.float64, copy=False)
                    detect[d] += np.bincount(ind, minlength=n_genes).astype(np.int32)
                    total[d] += np.bincount(ind, weights=dat, minlength=n_genes)
                    cursor = stop
                print(
                    f"{class_name} donor {d}: {n_cells[d]} cells, "
                    f"detect sum={detect[d].sum():.0f}, count sum={total[d].sum():.0f}",
                    flush=True,
                )
            stats[class_name] = {
                "donors": control_donors,
                "n_cells": n_cells,
                "detect": detect,
                "total": total,
            }

    donors = stats["DA"]["donors"]
    if donors != stats["nonDA"]["donors"]:
        raise RuntimeError("donor order differs")
    detect_da = np.stack([stats["DA"]["detect"][d] for d in donors])
    detect_nd = np.stack([stats["nonDA"]["detect"][d] for d in donors])
    total_da = np.stack([stats["DA"]["total"][d] for d in donors])
    total_nd = np.stack([stats["nonDA"]["total"][d] for d in donors])
    np.savez_compressed(
        os.path.join(OUT, "reference_gene_stats.npz"),
        genes=genes,
        donors=np.array(donors, dtype=object),
        n_da=np.array([stats["DA"]["n_cells"][d] for d in donors], dtype=np.int64),
        n_nd=np.array([stats["nonDA"]["n_cells"][d] for d in donors], dtype=np.int64),
        detect_da=detect_da,
        detect_nd=detect_nd,
        total_da=total_da,
        total_nd=total_nd,
    )
    summary = {
        "donors": donors,
        "n_da": {d: stats["DA"]["n_cells"][d] for d in donors},
        "n_nonDA": {d: stats["nonDA"]["n_cells"][d] for d in donors},
        "seconds": round(time.time() - started, 1),
    }
    with open(os.path.join(OUT, "reference_scan_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print("DONE", summary, flush=True)


if __name__ == "__main__":
    main()
