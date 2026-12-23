#!/usr/bin/env python3
"""Build protein-coding HGNC-harmonized ranks for GSE157783 neuronal nuclei."""
import json, os, tarfile, time
import numpy as np
import pandas as pd
from scipy import sparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "work", "results")
B = os.path.join(ROOT, "work", "data", "boundary")
TARGETS = ["TH", "SLC6A3", "DDC", "SLC18A2"]
EXCLUDE = set(TARGETS + ["PITX3", "FOXA2", "EN1", "LMX1B", "KCNJ6", "SNAP25", "SYT1", "RBFOX3", "NR4A2"])
NEURON_TYPES = {"DaNs", "GABA", "Excitatory", "Inhibitory", "CADPS2+ neurons"}


def pct(x, sorted_bg):
    if x <= 0: return 0.0
    l = int(np.searchsorted(sorted_bg, x, side="left")); r = int(np.searchsorted(sorted_bg, x, side="right"))
    return (l + 0.5 * (r - l)) / (len(sorted_bg) + 1.0)


def main():
    started = time.time()
    pool = np.load(os.path.join(RES, "pc_pool_genes.npy"), allow_pickle=True).astype(str)
    plook = {g: i for i, g in enumerate(pool)}
    with tarfile.open(os.path.join(B, "GSE157783_IPDCO_hg_midbrain_genes.tar.gz"), "r:gz") as t:
        genes = pd.read_csv(t.extractfile(t.getmembers()[0]), sep="\t")
    with tarfile.open(os.path.join(B, "GSE157783_IPDCO_hg_midbrain_cell.tar.gz"), "r:gz") as t:
        meta = pd.read_csv(t.extractfile(t.getmembers()[0]), sep="\t")
    hg = pd.read_csv(os.path.join(ROOT, "work", "data", "reference", "hgnc_complete_set.txt"), sep="\t", dtype=str, low_memory=False)
    pc = hg[hg.locus_group == "protein-coding gene"].copy()
    ens2sym = dict(zip(pc.ensembl_gene_id.str.split(".").str[0], pc.symbol))
    ens_col = genes.gene.astype(str).str.split(".").str[0]
    approved_raw = np.array([x if isinstance(x, str) else None for x in ens_col.map(ens2sym)], dtype=object)
    valid = np.zeros(len(genes), dtype=bool); seen = set()
    for i, a in enumerate(approved_raw):
        if a is not None and a not in EXCLUDE and not a.startswith("MT-") and not a.startswith("RPL") and not a.startswith("RPS") and a not in seen:
            valid[i] = True; seen.add(a)
    pool_map = np.full(len(genes), -1, dtype=np.int32)
    for i, a in enumerate(approved_raw):
        if valid[i] and a in plook: pool_map[i] = plook[a]
    target_idx = np.array([int(np.where(approved_raw == g)[0][0]) for g in TARGETS], dtype=np.int64)
    missing_pool = [g for g in pool if g not in seen]
    print("genes", len(genes), "eligible mapped PC", int(valid.sum()), "missing pool", len(missing_pool), flush=True)

    neuron_mask = meta.cell_ontology.isin(NEURON_TYPES).to_numpy()
    selected_pos = np.flatnonzero(neuron_mask)
    selected = meta.loc[neuron_mask].reset_index(drop=True)
    n_cells = len(selected)
    print("neurons", n_cells, selected.cell_ontology.value_counts().to_dict(), flush=True)
    path = os.path.join(B, "extracted", "IPDCO_hg_midbrain_UMI.tsv")
    with open(path, "r", encoding="utf-8") as f:
        header = f.readline().rstrip("\r\n").split("\t")
    assert header == meta.barcode.astype(str).tolist()
    coo_r, coo_c, coo_d = [], [], []
    offset = 0; tlast = time.time()
    reader = pd.read_csv(path, sep="\t", engine="c", chunksize=150, usecols=selected_pos, low_memory=False)
    for ci, chunk in enumerate(reader):
        if ci == 0:
            print("first chunk", chunk.shape, chunk.dtypes.iloc[0], flush=True)
        arr = chunk.to_numpy(); rr, cc = np.nonzero(arr)
        if len(rr):
            coo_r.append(cc.astype(np.int32)); coo_c.append((rr + offset).astype(np.int32)); coo_d.append(arr[rr, cc].astype(np.float32))
        offset += len(chunk)
        if (ci + 1) % 25 == 0 or time.time() - tlast > 20:
            print(f" genes={offset} elapsed={time.time()-started:.1f}s nnz~{sum(len(x) for x in coo_r)}", flush=True); tlast = time.time()
    assert offset == len(genes)
    raw = sparse.coo_matrix((np.concatenate(coo_d), (np.concatenate(coo_r), np.concatenate(coo_c))), shape=(n_cells, len(genes)), dtype=np.float32).tocsr()
    raw.sum_duplicates(); raw.sort_indices(); print("raw", raw.shape, raw.nnz, flush=True)
    out_c, out_d, ptr = [], [], [0]; tpct = np.zeros((n_cells, 4), np.float32); tcount = np.zeros((n_cells, 4), np.float32)
    for i in range(n_cells):
        a, b = int(raw.indptr[i]), int(raw.indptr[i + 1]); inds, vals = raw.indices[a:b], raw.data[a:b]
        sorted_bg = np.sort(vals[valid[inds]])
        for j, gi in enumerate(target_idx):
            pos = int(np.searchsorted(inds, gi))
            if pos < len(inds) and inds[pos] == gi:
                tcount[i, j] = vals[pos]; tpct[i, j] = pct(float(vals[pos]), sorted_bg)
        pm = pool_map[inds]; selk = pm >= 0; cols, cv = pm[selk], vals[selk]
        left = np.searchsorted(sorted_bg, cv, side="left"); right = np.searchsorted(sorted_bg, cv, side="right")
        ranks = ((left + 0.5 * (right - left)) / (len(sorted_bg) + 1.0)).astype(np.float32)
        order = np.argsort(cols); cols, ranks = cols[order], ranks[order]
        out_c.append(cols.astype(np.int32)); out_d.append(ranks); ptr.append(ptr[-1] + len(cols))
    X = sparse.csr_matrix((np.concatenate(out_d), np.concatenate(out_c), np.array(ptr, dtype=np.int64)), shape=(n_cells, len(pool)), dtype=np.float32)
    np.savez_compressed(os.path.join(RES, "pc_boundary_design.npz"), X_data=X.data, X_indices=X.indices, X_indptr=X.indptr, X_shape=X.shape,
                        target_percentiles=tpct, target_counts=tcount, cell_ids=selected.barcode.astype(str).to_numpy(dtype=object),
                        ontology=selected.cell_ontology.astype(str).to_numpy(dtype=object), patient=selected.patient.astype(str).to_numpy(dtype=object))
    summary = {"n_cells": n_cells, "n_genes": len(genes), "mapped_pc": int(valid.sum()), "missing_pool": missing_pool, "nnz_raw": int(raw.nnz), "nnz_ranks": int(X.nnz),
               "cell_types": selected.cell_ontology.value_counts().to_dict(), "patients": selected.patient.value_counts().to_dict(),
               "target_nonzero": {TARGETS[j]: int((tcount[:, j] > 0).sum()) for j in range(4)}, "seconds": round(time.time()-started, 1)}
    with open(os.path.join(RES, "pc_boundary_parse_summary.json"), "w", encoding="utf-8") as fh: json.dump(summary, fh, ensure_ascii=False, indent=2)
    print("DONE", {k: v for k, v in summary.items() if k != "missing_pool"}, "missing", len(missing_pool), flush=True)


if __name__ == "__main__":
    main()
