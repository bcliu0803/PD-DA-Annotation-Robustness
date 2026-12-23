#!/usr/bin/env python3
"""Parse GSE329625 Smart-seq gene expression for neuronal nuclei and build
the same relative-rank features used by the frozen reference models."""
import gzip
import json
import os
import time
import numpy as np
import pandas as pd
from scipy import sparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "work", "results")
EXT = os.path.join(ROOT, "work", "data", "external")
EXPR = os.path.join(EXT, "GSE329625_processed_gene_expression.stable.txt.gz")
META = os.path.join(EXT, "GSE329625_metadata_parsed.csv")
TARGETS = ["TH", "SLC6A3", "DDC", "SLC18A2"]
EXCLUDE = set(TARGETS + ["PITX3", "FOXA2", "EN1", "LMX1B", "KCNJ6", "SNAP25", "SYT1", "RBFOX3", "NR4A2"])


def percentile(x, sorted_bg):
    if x <= 0:
        return 0.0
    left = int(np.searchsorted(sorted_bg, x, side="left"))
    right = int(np.searchsorted(sorted_bg, x, side="right"))
    return (left + 0.5 * (right - left)) / (len(sorted_bg) + 1.0)


def main():
    started = time.time()
    pool_genes = np.load(os.path.join(RES, "rank_pool_genes.npy"), allow_pickle=True).astype(str)
    pool_lookup = {g: j for j, g in enumerate(pool_genes)}
    meta = pd.read_csv(META, dtype={"Sample_v2": str})
    neuron = meta.CellType.isin(["DaN", "GABA"]).to_numpy()
    selected_pos = np.flatnonzero(neuron)
    selected_ids = meta.loc[neuron, "row_id"].astype(str).tolist()
    n_cells = len(selected_ids)
    print(f"metadata rows={len(meta)} neurons={n_cells} of {len(meta)}", flush=True)
    with gzip.open(EXPR, "rt", encoding="utf-8", errors="replace", newline="") as f:
        header = f.readline().rstrip("\r\n").split("\t")
    print("header length", len(header), "first", header[:2], flush=True)
    if header != meta["row_id"].astype(str).tolist():
        raise RuntimeError("expression header does not exactly match parsed metadata row_id order")
    usecols = [0] + [int(p) + 1 for p in selected_pos]
    coo_rows, coo_cols, coo_data, gene_names = [], [], [], []
    offset = 0
    # The first header field is blank/omitted for the gene column, while every
    # data row starts with a gene symbol. Supply explicit names and skip the
    # original header line.
    reader = pd.read_csv(
        EXPR,
        compression="gzip",
        sep="\t",
        engine="c",
        chunksize=150,
        usecols=usecols,
        index_col=0,
        names=["gene"] + header,
        header=None,
        skiprows=1,
        low_memory=False,
    )
    tlast = time.time()
    for ci, chunk in enumerate(reader):
        names = chunk.index.astype(str).to_numpy()
        if ci == 0:
            print("first genes", names[:5].tolist(), "shape", chunk.shape, "dtype", chunk.dtypes.iloc[0], flush=True)
        arr = chunk.to_numpy()
        rr, cc = np.nonzero(arr)
        if len(rr):
            coo_rows.append(cc.astype(np.int32))
            coo_cols.append((rr + offset).astype(np.int32))
            coo_data.append(arr[rr, cc].astype(np.float32))
        gene_names.extend(names.tolist())
        offset += len(names)
        if (ci + 1) % 25 == 0 or time.time() - tlast > 20:
            print(f" genes={offset} elapsed={time.time()-started:.1f}s nnz~{sum(len(x) for x in coo_rows)}", flush=True)
            tlast = time.time()
    genes = np.array(gene_names, dtype=object)
    raw = sparse.coo_matrix((np.concatenate(coo_data), (np.concatenate(coo_rows), np.concatenate(coo_cols))), shape=(n_cells, len(genes)), dtype=np.float32).tocsr()
    raw.sum_duplicates()
    raw.sort_indices()
    np.save(os.path.join(RES, "external_genes.npy"), genes, allow_pickle=True)
    print(f"raw external CSR shape={raw.shape} nnz={raw.nnz}", flush=True)

    first = {}
    for i, g in enumerate(genes):
        if g not in first:
            first[g] = i
    missing_pool = [g for g in pool_genes if g not in first]
    missing_targets = [g for g in TARGETS if g not in first]
    if missing_targets:
        raise RuntimeError("external missing targets " + str(missing_targets))
    pool_map = np.full(len(genes), -1, dtype=np.int32)
    for g, col in pool_lookup.items():
        if g in first:
            pool_map[first[g]] = col
    target_idx = np.array([first[g] for g in TARGETS], dtype=np.int64)
    excluded = np.array([(g in EXCLUDE) or g.startswith("MT-") for g in genes])
    out_cols, out_data, indptr = [], [], [0]
    target_pct = np.zeros((n_cells, 4), dtype=np.float32)
    target_counts = np.zeros((n_cells, 4), dtype=np.float32)
    for i in range(n_cells):
        a, b = int(raw.indptr[i]), int(raw.indptr[i + 1])
        inds, vals = raw.indices[a:b], raw.data[a:b]
        sorted_bg = np.sort(vals[~excluded[inds]])
        for j, gi in enumerate(target_idx):
            pos = int(np.searchsorted(inds, gi))
            if pos < len(inds) and inds[pos] == gi:
                target_counts[i, j] = vals[pos]
                target_pct[i, j] = percentile(float(vals[pos]), sorted_bg)
        pm = pool_map[inds]
        sel = pm >= 0
        cols, cv = pm[sel], vals[sel]
        left = np.searchsorted(sorted_bg, cv, side="left")
        right = np.searchsorted(sorted_bg, cv, side="right")
        ranks = ((left + 0.5 * (right - left)) / (len(sorted_bg) + 1.0)).astype(np.float32)
        order = np.argsort(cols)
        cols, ranks = cols[order], ranks[order]
        out_cols.append(cols.astype(np.int32))
        out_data.append(ranks)
        indptr.append(indptr[-1] + len(cols))
        if (i + 1) % 1000 == 0:
            print(f" ranked {i+1}/{n_cells} elapsed={time.time()-started:.1f}s", flush=True)
    X = sparse.csr_matrix((np.concatenate(out_data), np.concatenate(out_cols), np.array(indptr, dtype=np.int64)), shape=(n_cells, len(pool_genes)), dtype=np.float32)
    selmeta = meta.loc[neuron].reset_index(drop=True)
    np.savez_compressed(
        os.path.join(RES, "external_neuron_design.npz"),
        X_data=X.data, X_indices=X.indices, X_indptr=X.indptr, X_shape=X.shape,
        target_percentiles=target_pct, target_counts=target_counts,
        cell_ids=np.array(selected_ids, dtype=object),
        sample_ids=selmeta.Sample_v2.astype(str).to_numpy(dtype=object),
        disease=selmeta.Disease.astype(str).to_numpy(dtype=object),
        sex=selmeta.Sex.astype(str).to_numpy(dtype=object),
        cell_type=selmeta.CellType.astype(str).to_numpy(dtype=object),
        cell_subtype=selmeta.CellSubType.astype(str).to_numpy(dtype=object),
        replicate=selmeta.replicate_puncture.astype(str).to_numpy(dtype=object),
        metadata_nCount=selmeta.nCount_RNA.to_numpy(dtype=np.float32),
        metadata_nFeature=selmeta.nFeature_RNA.to_numpy(dtype=np.float32),
    )
    summary = {
        "n_metadata": int(len(meta)), "n_neurons": int(n_cells), "n_genes": int(len(genes)),
        "nnz_raw": int(raw.nnz), "nnz_ranks": int(X.nnz), "missing_pool": missing_pool,
        "target_nonzero": {TARGETS[j]: int((target_counts[:, j] > 0).sum()) for j in range(4)},
        "seconds": round(time.time() - started, 1),
    }
    with open(os.path.join(RES, "external_parse_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print("DONE", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
