#!/usr/bin/env python3
"""Build sparse within-nucleus relative-rank features for the 8 control donors.

For each nucleus, non-zero counts of eligible background genes are ranked by
average ties and divided by (n_detected_background + 1). Undetected genes are
zero. The four target genes are excluded from the ranking universe and stored
as their own relative percentiles for model A.
"""
import json
import os
import time
import h5py
import numpy as np
from scipy import sparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF = os.path.join(ROOT, "work", "data", "reference")
OUT = os.path.join(ROOT, "work", "results")
os.makedirs(OUT, exist_ok=True)

TARGETS = ["TH", "SLC6A3", "DDC", "SLC18A2"]
RESERVED = ["PITX3", "FOXA2", "EN1", "LMX1B", "KCNJ6"]
MOTHER_POOL = ["SNAP25", "SYT1", "RBFOX3"]
EXTRA_EXCLUDE = ["NR4A2"]
EXCLUDE = set(TARGETS + RESERVED + MOTHER_POOL + EXTRA_EXCLUDE)
N_POOL = 8000
FILES = [
    ("DA", os.path.join(REF, "GSE178265_DA.stable.h5ad")),
    ("nonDA", os.path.join(REF, "GSE178265_nonDA.stable.h5ad")),
]


def decode(values):
    return np.array([v.decode() if isinstance(v, (bytes, np.bytes_)) else str(v) for v in values])


def target_percentiles(inds, vals, sorted_bg, n_bg, target_idx):
    out = np.zeros(len(target_idx), dtype=np.float32)
    for j, gi in enumerate(target_idx):
        p = int(np.searchsorted(inds, gi))
        if p < len(inds) and inds[p] == gi and vals[p] > 0:
            x = vals[p]
            left = int(np.searchsorted(sorted_bg, x, side="left"))
            right = int(np.searchsorted(sorted_bg, x, side="right"))
            out[j] = (left + 0.5 * (right - left)) / (n_bg + 1.0)
    return out


def main():
    started = time.time()
    s = np.load(os.path.join(OUT, "reference_gene_stats.npz"), allow_pickle=True)
    genes = s["genes"].astype(str)
    donors = s["donors"].astype(str)
    n_da = s["n_da"]
    n_nd = s["n_nd"]
    det_da = s["detect_da"]
    det_nd = s["detect_nd"]
    mean_da = (det_da / n_da[:, None]).mean(axis=0)
    mean_nd = (det_nd / n_nd[:, None]).mean(axis=0)
    score = np.maximum(mean_da, mean_nd)
    eligible = np.array(
        [
            (g not in EXCLUDE)
            and (not g.startswith("MT-"))
            and (not g.startswith("RPL"))
            and (not g.startswith("RPS"))
            and g not in {"", "nan"}
            for g in genes
        ]
    )
    order = np.argsort(np.where(eligible, score, -1.0))[::-1]
    order = order[eligible[order]][:N_POOL]
    pool_genes = genes[order]
    pool_set = set(pool_genes.tolist())
    pool_map = np.full(len(genes), -1, dtype=np.int32)
    for col, gi in enumerate(order):
        pool_map[gi] = col
    target_idx = np.array([int(np.where(genes == g)[0][0]) for g in TARGETS], dtype=np.int64)
    excluded_bool = np.array([(g in EXCLUDE) or g.startswith("MT-") for g in genes])
    np.save(os.path.join(OUT, "rank_pool_genes.npy"), pool_genes)
    np.save(os.path.join(OUT, "target_names.npy"), np.array(TARGETS))
    print("pool", len(pool_genes), "target idx", target_idx.tolist(), flush=True)
    print("top 20", pool_genes[:20].tolist(), flush=True)

    row_chunks = []
    target_chunks = []
    label_chunks = []
    donor_chunks = []
    class_counts = {}
    row_cursor = 0
    for class_name, path in FILES:
        class_label = 1 if class_name == "DA" else 0
        with h5py.File(path, "r") as f:
            donor_cats = decode(f["obs/donor_id/categories"][:])
            donor_codes = f["obs/donor_id/codes"][:]
            disease_cats = decode(f["obs/disease/categories"][:])
            disease_codes = f["obs/disease/codes"][:]
            control = np.array([disease_cats[c] == "normal" for c in disease_codes])
            n_controls = int(control.sum())
            class_counts[class_name] = n_controls
            indptr = f["X/indptr"][:]
            data_ds = f["X/data"]
            ind_ds = f["X/indices"]
            cursor = 0
            while cursor < n_controls:
                stop = min(n_controls, cursor + 1500)
                ind_chunk = []
                data_chunk = []
                indptr_local = [0]
                target_chunk = np.zeros((stop - cursor, 4), dtype=np.float32)
                for rr, row in enumerate(range(cursor, stop)):
                    a = int(indptr[row])
                    b = int(indptr[row + 1])
                    inds = ind_ds[a:b].astype(np.int64, copy=False)
                    vals = data_ds[a:b].astype(np.float32, copy=False)
                    bg_mask = ~excluded_bool[inds]
                    vals_bg = vals[bg_mask]
                    sorted_bg = np.sort(vals_bg)
                    n_bg = len(sorted_bg)
                    target_chunk[rr] = target_percentiles(inds, vals, sorted_bg, n_bg, target_idx)
                    pm = pool_map[inds]
                    sel = pm >= 0
                    cols = pm[sel]
                    cv = vals[sel]
                    left = np.searchsorted(sorted_bg, cv, side="left")
                    right = np.searchsorted(sorted_bg, cv, side="right")
                    ranks = ((left + 0.5 * (right - left)) / (n_bg + 1.0)).astype(np.float32)
                    ord_cols = np.argsort(cols)
                    cols = cols[ord_cols]
                    ranks = ranks[ord_cols]
                    ind_chunk.append(cols.astype(np.int32))
                    data_chunk.append(ranks)
                    indptr_local.append(indptr_local[-1] + len(cols))
                chunk = sparse.csr_matrix(
                    (
                        np.concatenate(data_chunk),
                        np.concatenate(ind_chunk),
                        np.array(indptr_local, dtype=np.int64),
                    ),
                    shape=(stop - cursor, N_POOL),
                    dtype=np.float32,
                )
                row_chunks.append(chunk)
                target_chunks.append(target_chunk)
                label_chunks.append(np.full(stop - cursor, class_label, dtype=np.int8))
                donor_chunks.append(donor_codes[cursor:stop].astype(np.int8))
                row_cursor += stop - cursor
                cursor = stop
                print(
                    f"{class_name}: {cursor}/{n_controls} rows; "
                    f"chunk nnz={chunk.nnz}; total nnz~{sum(x.nnz for x in row_chunks)}",
                    flush=True,
                )

    X = sparse.vstack(row_chunks, format="csr")
    X.sort_indices()
    targets = np.vstack(target_chunks)
    labels = np.concatenate(label_chunks)
    donor_idx = np.concatenate(donor_chunks)
    np.savez(
        os.path.join(OUT, "reference_design.npz"),
        X_data=X.data,
        X_indices=X.indices,
        X_indptr=X.indptr,
        X_shape=X.shape,
        target_percentiles=targets,
        labels=labels,
        donor_idx=donor_idx,
        donors=donors,
        target_names=np.array(TARGETS),
    )
    summary = {
        "n_rows": int(X.shape[0]),
        "n_pool": int(X.shape[1]),
        "nnz": int(X.nnz),
        "class_counts": class_counts,
        "target_nonzero": {TARGETS[j]: int((targets[:, j] > 0).sum()) for j in range(4)},
        "target_mean_positive": {
            TARGETS[j]: float(targets[targets[:, j] > 0, j].mean()) if np.any(targets[:, j] > 0) else None
            for j in range(4)
        },
        "donors": donors.tolist(),
        "seconds": round(time.time() - started, 1),
    }
    with open(os.path.join(OUT, "reference_design_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print("DONE", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
