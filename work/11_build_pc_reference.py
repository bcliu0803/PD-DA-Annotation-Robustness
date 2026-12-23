#!/usr/bin/env python3
"""Platform-harmonized protein-coding reference design.

Uses HGNC-approved symbols and aliases, ranks only detected eligible
protein-coding genes within each nucleus, and keeps 8,000 candidate background
genes shared by reference, discovery and external platforms."""
import collections
import json
import os
import time
import h5py
import numpy as np
import pandas as pd
from scipy import sparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "work", "results")
REF = os.path.join(ROOT, "work", "data", "reference")
HGNC = os.path.join(REF, "hgnc_complete_set.txt")
TARGETS = ["TH", "SLC6A3", "DDC", "SLC18A2"]
EXCLUDE = set(TARGETS + ["PITX3", "FOXA2", "EN1", "LMX1B", "KCNJ6", "SNAP25", "SYT1", "RBFOX3", "NR4A2"])
N_POOL = 8000
FILES = [("DA", os.path.join(REF, "GSE178265_DA.stable.h5ad")), ("nonDA", os.path.join(REF, "GSE178265_nonDA.stable.h5ad"))]


def decode(values):
    return np.array([v.decode() if isinstance(v, (bytes, np.bytes_)) else str(v) for v in values])


def hgnc_mapping():
    h = pd.read_csv(HGNC, sep="\t", dtype=str, low_memory=False)
    pc = h[h.locus_group == "protein-coding gene"].copy()
    approved = set(pc.symbol.dropna())
    alias = collections.defaultdict(set)
    for _, r in pc.iterrows():
        for col in ("alias_symbol", "prev_symbol"):
            if pd.notna(r[col]):
                for x in str(r[col]).split("|"):
                    x = x.strip()
                    if x and x not in approved:
                        alias[x].add(r.symbol)
    unique = {x: next(iter(v)) for x, v in alias.items() if len(v) == 1}

    def mapper(g):
        return g if g in approved else unique.get(g)

    return approved, mapper


def percentile(x, sorted_bg):
    if x <= 0:
        return 0.0
    left = int(np.searchsorted(sorted_bg, x, side="left"))
    right = int(np.searchsorted(sorted_bg, x, side="right"))
    return (left + 0.5 * (right - left)) / (len(sorted_bg) + 1.0)


def main():
    started = time.time()
    approved, mapper = hgnc_mapping()
    stats = np.load(os.path.join(RES, "reference_gene_stats.npz"), allow_pickle=True)
    raw_genes = stats["genes"].astype(str)
    approved_raw = np.array([mapper(g) for g in raw_genes], dtype=object)
    eligible_name = np.array(
        [
            (a is not None)
            and (a not in EXCLUDE)
            and (not a.startswith("MT-"))
            and (not a.startswith("RPL"))
            and (not a.startswith("RPS"))
            for a in approved_raw
        ],
        dtype=bool,
    )
    # Keep one raw gene for each approved symbol: the one with highest total detection.
    overall_detect = stats["detect_da"].sum(axis=0) + stats["detect_nd"].sum(axis=0)
    best = {}
    for i, ok in enumerate(eligible_name):
        if ok:
            a = approved_raw[i]
            if a not in best or overall_detect[i] > overall_detect[best[a]]:
                best[a] = i
    keep = np.zeros(len(raw_genes), dtype=bool)
    for i in best.values():
        keep[i] = True
    eligible_raw = keep
    score = np.maximum(
        (stats["detect_da"] / stats["n_da"][:, None]).mean(axis=0),
        (stats["detect_nd"] / stats["n_nd"][:, None]).mean(axis=0),
    )
    candidates = sorted(best.items(), key=lambda kv: score[kv[1]], reverse=True)
    pool_pairs = candidates[:N_POOL]
    pool_genes = np.array([a for a, _ in pool_pairs], dtype=object)
    pool_raw = np.array([i for _, i in pool_pairs], dtype=np.int64)
    pool_map = np.full(len(raw_genes), -1, dtype=np.int32)
    for col, raw_i in enumerate(pool_raw):
        pool_map[raw_i] = col
    target_idx = np.array([int(np.where(approved_raw == g)[0][0]) for g in TARGETS], dtype=np.int64)
    np.save(os.path.join(RES, "pc_pool_genes.npy"), pool_genes)
    np.save(os.path.join(RES, "pc_pool_reference_rawidx.npy"), pool_raw)
    print(f"approved protein-coding={len(approved)} eligible raw={eligible_raw.sum()} pool={len(pool_genes)}", flush=True)
    print("pool top20", pool_genes[:20].tolist(), flush=True)

    row_chunks, target_chunks, label_chunks, donor_chunks = [], [], [], []
    for class_name, path in FILES:
        class_label = 1 if class_name == "DA" else 0
        with h5py.File(path, "r") as f:
            donor_cats = decode(f["obs/donor_id/categories"][:])
            donor_codes = f["obs/donor_id/codes"][:]
            disease_cats = decode(f["obs/disease/categories"][:])
            disease_codes = f["obs/disease/codes"][:]
            controls = np.array([disease_cats[c] == "normal" for c in disease_codes])
            n_controls = int(controls.sum())
            indptr = f["X/indptr"][:]
            data_ds, ind_ds = f["X/data"], f["X/indices"]
            cursor = 0
            while cursor < n_controls:
                stop = min(n_controls, cursor + 1500)
                inds_list, data_list, local_ptr = [], [], [0]
                target_chunk = np.zeros((stop - cursor, 4), dtype=np.float32)
                for rr, row in enumerate(range(cursor, stop)):
                    a, b = int(indptr[row]), int(indptr[row + 1])
                    inds = ind_ds[a:b].astype(np.int64, copy=False)
                    vals = data_ds[a:b].astype(np.float32, copy=False)
                    bgmask = eligible_raw[inds]
                    sorted_bg = np.sort(vals[bgmask])
                    n_bg = len(sorted_bg)
                    for j, gi in enumerate(target_idx):
                        pos = int(np.searchsorted(inds, gi))
                        if pos < len(inds) and inds[pos] == gi:
                            target_chunk[rr, j] = percentile(float(vals[pos]), sorted_bg)
                    pm = pool_map[inds]
                    sel = pm >= 0
                    cols, cv = pm[sel], vals[sel]
                    left = np.searchsorted(sorted_bg, cv, side="left")
                    right = np.searchsorted(sorted_bg, cv, side="right")
                    ranks = ((left + 0.5 * (right - left)) / (n_bg + 1.0)).astype(np.float32)
                    order = np.argsort(cols)
                    cols, ranks = cols[order], ranks[order]
                    inds_list.append(cols.astype(np.int32))
                    data_list.append(ranks)
                    local_ptr.append(local_ptr[-1] + len(cols))
                chunk = sparse.csr_matrix(
                    (np.concatenate(data_list), np.concatenate(inds_list), np.array(local_ptr, dtype=np.int64)),
                    shape=(stop - cursor, N_POOL), dtype=np.float32
                )
                row_chunks.append(chunk)
                target_chunks.append(target_chunk)
                label_chunks.append(np.full(stop - cursor, class_label, dtype=np.int8))
                donor_chunks.append(donor_codes[cursor:stop].astype(np.int16))
                cursor = stop
                print(f"{class_name}: {cursor}/{n_controls} rows nnz~{sum(x.nnz for x in row_chunks)}", flush=True)
    X = sparse.vstack(row_chunks, format="csr")
    X.sort_indices()
    np.savez(
        os.path.join(RES, "pc_reference_design.npz"),
        X_data=X.data, X_indices=X.indices, X_indptr=X.indptr, X_shape=X.shape,
        target_percentiles=np.vstack(target_chunks), labels=np.concatenate(label_chunks),
        donor_idx=np.concatenate(donor_chunks), donors=np.load(os.path.join(RES, "reference_gene_stats.npz"), allow_pickle=True)["donors"],
        target_names=np.array(TARGETS),
    )
    summary = {
        "n_rows": int(X.shape[0]), "n_pool": int(X.shape[1]), "nnz": int(X.nnz),
        "pool_genes": pool_genes.tolist(),
        "target_nonzero": {TARGETS[j]: int((np.vstack(target_chunks)[:, j] > 0).sum()) for j in range(4)},
        "seconds": round(time.time() - started, 1),
    }
    with open(os.path.join(RES, "pc_reference_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print("DONE", {k: v for k, v in summary.items() if k != "pool_genes"}, flush=True)


if __name__ == "__main__":
    main()
