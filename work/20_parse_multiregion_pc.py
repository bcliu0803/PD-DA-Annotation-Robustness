#!/usr/bin/env python3
"""Build protein-coding HGNC-harmonized rank features for the extracted
multi-region substantia-nigra neuronal raw-count H5AD."""
import json, os, time
import h5py, numpy as np, pandas as pd
from scipy import sparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "work", "results")
SUB = os.path.join(ROOT, "work", "data", "multiregion_pd_subset", "multiregion_PD_SN_neurons_raw.h5ad")
TARGETS = ["TH", "SLC6A3", "DDC", "SLC18A2"]
EXCLUDE = set(TARGETS + ["PITX3", "FOXA2", "EN1", "LMX1B", "KCNJ6", "SNAP25", "SYT1", "RBFOX3", "NR4A2"])


def dec(x):
    return np.array([v.decode() if isinstance(v, (bytes, np.bytes_)) else str(v) for v in x])


def obs_col(f, k):
    o = f["obs"][k]
    if isinstance(o, h5py.Group):
        enc = o.attrs.get("encoding-type", "")
        if isinstance(enc, bytes):
            enc = enc.decode()
        if enc == "categorical":
            cats = dec(o["categories"][:])
            return cats[o["codes"][:]]
        if "values" in o:
            return dec(o["values"][:])
        raise KeyError(f"unsupported obs encoding for {k}: {enc}")
    return o[:]


def var_col(f, k):
    o = f["var"][k]
    if isinstance(o, h5py.Group):
        enc = o.attrs.get("encoding-type", "")
        if isinstance(enc, bytes):
            enc = enc.decode()
        if enc == "categorical":
            cats = dec(o["categories"][:])
            return cats[o["codes"][:]]
        if "values" in o:
            return dec(o["values"][:])
        raise KeyError(f"unsupported var encoding for {k}: {enc}")
    return o[:]


def pct(x, sb):
    if x <= 0: return 0.0
    l = int(np.searchsorted(sb, x, side="left")); r = int(np.searchsorted(sb, x, side="right"))
    return (l + 0.5 * (r - l)) / (len(sb) + 1.0)


def main():
    started = time.time()
    pool = np.load(os.path.join(RES, "pc_pool_genes.npy"), allow_pickle=True).astype(str); plook = {g: i for i, g in enumerate(pool)}
    hg = pd.read_csv(os.path.join(ROOT, "work", "data", "reference", "hgnc_complete_set.txt"), sep="\t", dtype=str, low_memory=False)
    pc = hg[hg.locus_group == "protein-coding gene"]; approved = set(pc.symbol.dropna())
    with h5py.File(SUB, "r") as f:
        # anndata writes observation index as obs/_index or the attribute-named key.
        cell_ids = obs_col(f, "bpcells_name").astype(str)
        def oc(k):
            o = f["obs"][k]
            if isinstance(o, h5py.Group): return dec(o["categories"][:])[o["codes"][:]]
            return o[:]
        disease = oc("disease").astype(str); donor = oc("donor_id").astype(str); author = oc("author_cell_type").astype(str)
        cell_type = oc("cell_type").astype(str); sex = oc("sex").astype(str); age = oc("development_stage").astype(str)
        gene_ids = var_col(f, "_index").astype(str)
        genes = var_col(f, "feature_name").astype(str)
        valid = np.zeros(len(genes), dtype=bool); seen = set()
        for i, g in enumerate(genes):
            if g in approved and g not in EXCLUDE and not g.startswith("MT-") and not g.startswith("RPL") and not g.startswith("RPS") and g not in seen:
                valid[i] = True; seen.add(g)
        pool_map = np.full(len(genes), -1, dtype=np.int32)
        for i, g in enumerate(genes):
            if valid[i] and g in plook: pool_map[i] = plook[g]
        missing_pool = [g for g in pool if g not in seen]
        target_idx = np.array([int(np.where(genes == g)[0][0]) for g in TARGETS], dtype=np.int64)
        print("cells", len(cell_ids), "genes", len(genes), "valid PC", int(valid.sum()), "missing pool", len(missing_pool), flush=True)
        data, indices, indptr = f["X"]["data"], f["X"]["indices"], f["X"]["indptr"]
        n = len(cell_ids); out_c, out_d, ptr = [], [], [0]; tpct = np.zeros((n, 4), np.float32); tcount = np.zeros((n, 4), np.float32)
        for i in range(n):
            a, b = int(indptr[i]), int(indptr[i + 1]); inds = indices[a:b].astype(np.int64, copy=False); vals = data[a:b].astype(np.float32, copy=False)
            sb = np.sort(vals[valid[inds]])
            for j, gi in enumerate(target_idx):
                pos = int(np.searchsorted(inds, gi))
                if pos < len(inds) and inds[pos] == gi:
                    tcount[i, j] = vals[pos]; tpct[i, j] = pct(float(vals[pos]), sb)
            pm = pool_map[inds]; sel = pm >= 0; cols, cv = pm[sel], vals[sel]
            left = np.searchsorted(sb, cv, side="left"); right = np.searchsorted(sb, cv, side="right")
            ranks = ((left + 0.5 * (right - left)) / (len(sb) + 1.0)).astype(np.float32)
            order = np.argsort(cols); cols, ranks = cols[order], ranks[order]
            out_c.append(cols.astype(np.int32)); out_d.append(ranks); ptr.append(ptr[-1] + len(cols))
            if (i + 1) % 5000 == 0: print(" ranked", i + 1, "elapsed", round(time.time() - started, 1), flush=True)
    X = sparse.csr_matrix((np.concatenate(out_d), np.concatenate(out_c), np.array(ptr, dtype=np.int64)), shape=(n, len(pool)), dtype=np.float32)
    np.savez_compressed(os.path.join(RES, "pc_multiregion_design.npz"), X_data=X.data, X_indices=X.indices, X_indptr=X.indptr, X_shape=X.shape,
                        target_percentiles=tpct, target_counts=tcount, cell_ids=cell_ids, gene_ids=gene_ids,
                        disease=disease, donor_id=donor, author_cell_type=author, cell_type=cell_type, sex=sex, age=age)
    summary = {"n_cells": n, "n_genes": len(genes), "mapped_pc": int(valid.sum()), "missing_pool": missing_pool, "nnz_ranks": int(X.nnz),
               "target_nonzero": {TARGETS[j]: int((tcount[:, j] > 0).sum()) for j in range(4)}, "seconds": round(time.time() - started, 1)}
    with open(os.path.join(RES, "pc_multiregion_parse_summary.json"), "w", encoding="utf-8") as fh: json.dump(summary, fh, ensure_ascii=False, indent=2)
    print("DONE", {k: v for k, v in summary.items() if k != "missing_pool"}, "missing", len(missing_pool), flush=True)


if __name__ == "__main__":
    main()
