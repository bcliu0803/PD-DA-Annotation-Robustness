#!/usr/bin/env python3
"""Build protein-coding HGNC-harmonized ranks for discovery GSE243639 or
external GSE329625 using the same pc_pool_genes as the reference design."""
import argparse, collections, csv, gzip, json, os, re, time
import xml.etree.ElementTree as ET
import zipfile
import numpy as np
import pandas as pd
from scipy import sparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "work", "results")
HGNC = os.path.join(ROOT, "work", "data", "reference", "hgnc_complete_set.txt")
TARGETS = ["TH", "SLC6A3", "DDC", "SLC18A2"]
EXCLUDE = set(TARGETS + ["PITX3", "FOXA2", "EN1", "LMX1B", "KCNJ6", "SNAP25", "SYT1", "RBFOX3", "NR4A2"])


def hgnc_mapping():
    h = pd.read_csv(HGNC, sep="\t", dtype=str, low_memory=False)
    pc = h[h.locus_group == "protein-coding gene"]
    approved = set(pc.symbol.dropna())
    alias = collections.defaultdict(set)
    for _, r in pc.iterrows():
        for col in ("alias_symbol", "prev_symbol"):
            if pd.notna(r[col]):
                for x in str(r[col]).split("|"):
                    x = x.strip()
                    if x and x not in approved:
                        alias[x].add(r.symbol)
    uniq = {x: next(iter(v)) for x, v in alias.items() if len(v) == 1}
    return approved, lambda g: g if g in approved else uniq.get(g)


def read_workbook():
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    p = os.path.join(ROOT, "work", "feasibility", "GSE243639_UMAP_coordinates.xlsx")
    with zipfile.ZipFile(p) as z:
        root = ET.fromstring(z.read("xl/sharedStrings.xml"))
        ss = ["".join(t.text or "" for t in si.iter(ns + "t")) for si in root]
        def rows(name):
            out = []
            with z.open(name) as f:
                for ev, el in ET.iterparse(f, events=("end",)):
                    if el.tag == ns + "row":
                        vals = []
                        for c in el.findall(ns + "c"):
                            v = c.find(ns + "v"); txt = "" if v is None else v.text
                            if c.attrib.get("t") == "s" and txt: txt = ss[int(txt)]
                            vals.append(txt)
                        out.append(vals); el.clear()
            return [dict(zip(out[0], r)) for r in out[1:]]
        return rows("xl/worksheets/sheet1.xml"), rows("xl/worksheets/sheet4.xml")


def pct(x, sorted_bg):
    if x <= 0: return 0.0
    l = int(np.searchsorted(sorted_bg, x, side="left")); r = int(np.searchsorted(sorted_bg, x, side="right"))
    return (l + 0.5 * (r - l)) / (len(sorted_bg) + 1.0)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("dataset", choices=["discovery", "external"]); args = ap.parse_args()
    started = time.time(); approved, mapper = hgnc_mapping()
    pool = np.load(os.path.join(RES, "pc_pool_genes.npy"), allow_pickle=True).astype(str)
    plook = {g: i for i, g in enumerate(pool)}
    coo_r, coo_c, coo_d, genes = [], [], [], []
    offset = 0
    if args.dataset == "discovery":
        path = os.path.join(ROOT, "work", "data", "discovery", "GSE243639_Filtered_count_table.stable.csv.gz")
        high, neurons = read_workbook(); sublabel = {r["CELL_ID"]: r["IDENT"] for r in neurons}
        with gzip.open(path, "rt", encoding="utf-8", errors="replace", newline="") as f: header = next(csv.reader([f.readline()]))
        mids = [re.sub(r"\.(\d+)$", r"-\1", x) for x in header[1:]]; wids = [r["CELL_ID"] for r in high]
        assert mids == wids
        sel = [i for i, r in enumerate(high) if r["IDENT"] == "Neurons"]
        cell_ids = [wids[i] for i in sel]; usecols = [0] + [p + 1 for p in sel]
        reader = pd.read_csv(path, compression="gzip", engine="c", chunksize=150, usecols=usecols, index_col=0, low_memory=False)
    else:
        path = os.path.join(ROOT, "work", "data", "external", "GSE329625_processed_gene_expression.stable.txt.gz")
        meta = pd.read_csv(os.path.join(ROOT, "work", "data", "external", "GSE329625_metadata_parsed.csv"), dtype={"Sample_v2": str})
        neuron = meta.CellType.isin(["DaN", "GABA"]).to_numpy(); sel = np.flatnonzero(neuron); cell_ids = meta.loc[neuron, "row_id"].astype(str).tolist()
        with gzip.open(path, "rt", encoding="utf-8", errors="replace", newline="") as f: header = f.readline().rstrip("\r\n").split("\t")
        assert header == meta.row_id.astype(str).tolist()
        usecols = [0] + [int(p) + 1 for p in sel]
        reader = pd.read_csv(path, compression="gzip", sep="\t", engine="c", chunksize=150, usecols=usecols, index_col=0,
                             names=["gene"] + header, header=None, skiprows=1, low_memory=False)
    n_cells = len(cell_ids); print(args.dataset, "cells", n_cells, flush=True)
    tlast = time.time()
    for ci, chunk in enumerate(reader):
        names = chunk.index.astype(str).to_numpy(); arr = chunk.to_numpy(); rr, cc = np.nonzero(arr)
        if len(rr):
            coo_r.append(cc.astype(np.int32)); coo_c.append((rr + offset).astype(np.int32)); coo_d.append(arr[rr, cc].astype(np.float32))
        genes.extend(names.tolist()); offset += len(names)
        if (ci + 1) % 25 == 0 or time.time() - tlast > 20:
            print(" genes", offset, "elapsed", round(time.time() - started, 1), flush=True); tlast = time.time()
    genes = np.array(genes, dtype=object)
    raw = sparse.coo_matrix((np.concatenate(coo_d), (np.concatenate(coo_r), np.concatenate(coo_c))), shape=(n_cells, len(genes)), dtype=np.float32).tocsr()
    raw.sum_duplicates(); raw.sort_indices(); print("raw", raw.shape, raw.nnz, flush=True)
    approved_raw = np.array([mapper(g) for g in genes], dtype=object)
    valid = np.zeros(len(genes), dtype=bool); seen = set()
    for i, a in enumerate(approved_raw):
        if a is not None and a not in EXCLUDE and not a.startswith("MT-") and not a.startswith("RPL") and not a.startswith("RPS") and a not in seen:
            valid[i] = True; seen.add(a)
    pool_map = np.full(len(genes), -1, dtype=np.int32)
    for i, a in enumerate(approved_raw):
        if valid[i] and a in plook: pool_map[i] = plook[a]
    missing_pool = [g for g in pool if g not in seen]
    target_idx = np.array([int(np.where(approved_raw == g)[0][0]) for g in TARGETS], dtype=np.int64)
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
    prefix = "pc_discovery_design.npz" if args.dataset == "discovery" else "pc_external_design.npz"
    save = dict(X_data=X.data, X_indices=X.indices, X_indptr=X.indptr, X_shape=X.shape, target_percentiles=tpct, target_counts=tcount, cell_ids=np.array(cell_ids, dtype=object))
    if args.dataset == "discovery":
        workset = set(cell_ids)
        save.update(donor_ids=np.array([c.split("_")[0] for c in cell_ids], dtype=object), author_sublabel=np.array([sublabel.get(c, "") for c in cell_ids], dtype=object))
        high_neurons = set(cell_ids)
        # diagnosis is attached later from clinical table; save just IDs here
    else:
        sm = meta.loc[neuron].reset_index(drop=True)
        save.update(sample_ids=sm.Sample_v2.astype(str).to_numpy(dtype=object), disease=sm.Disease.astype(str).to_numpy(dtype=object),
                    sex=sm.Sex.astype(str).to_numpy(dtype=object), cell_type=sm.CellType.astype(str).to_numpy(dtype=object),
                    cell_subtype=sm.CellSubType.astype(str).to_numpy(dtype=object), replicate=sm.replicate_puncture.astype(str).to_numpy(dtype=object),
                    metadata_nCount=sm.nCount_RNA.to_numpy(np.float32), metadata_nFeature=sm.nFeature_RNA.to_numpy(np.float32))
    np.savez_compressed(os.path.join(RES, prefix), **save)
    summary = {"dataset": args.dataset, "n_cells": n_cells, "n_genes_raw": len(genes), "mapped_pc_eligible_raw": int(valid.sum()), "n_pool": len(pool), "missing_pool": missing_pool,
               "nnz_raw": int(raw.nnz), "nnz_ranks": int(X.nnz), "target_nonzero": {TARGETS[j]: int((tcount[:, j] > 0).sum()) for j in range(4)}, "seconds": round(time.time() - started, 1)}
    with open(os.path.join(RES, prefix.replace(".npz", "_summary.json")), "w", encoding="utf-8") as fh: json.dump(summary, fh, ensure_ascii=False, indent=2)
    if args.dataset == "external":
        disc_summary = os.path.join(RES, "pc_discovery_design_summary.json")
        if os.path.exists(disc_summary):
            with open(disc_summary, encoding="utf-8") as fh:
                discovery_summary = json.load(fh)
            missing_common = set(discovery_summary["missing_pool"]) | set(summary["missing_pool"])
            common_mask = ~np.isin(pool, list(missing_common))
            np.save(os.path.join(RES, "pc_pool_available_mask.npy"), common_mask)
            print("common pool coverage", int(common_mask.sum()), "/", len(common_mask), flush=True)
    print("DONE", {k: v for k, v in summary.items() if k != "missing_pool"}, "missing_pool", len(missing_pool), flush=True)


if __name__ == "__main__":
    main()
