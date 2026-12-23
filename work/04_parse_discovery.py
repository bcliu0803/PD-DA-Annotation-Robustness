#!/usr/bin/env python3
"""Parse the GSE243639 processed count table for the author-defined
high-level neuronal mother pool and build the same rank features as the
reference models."""
import csv
import gzip
import json
import os
import re
import time
import xml.etree.ElementTree as ET
import zipfile
import numpy as np
import pandas as pd
from scipy import sparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "work", "results")
DATA = os.path.join(ROOT, "work", "data", "discovery")
FEAS = os.path.join(ROOT, "work", "feasibility")
os.makedirs(RES, exist_ok=True)

COUNT_GZ = os.path.join(DATA, "GSE243639_Filtered_count_table.stable.csv.gz")
WORKBOOK = os.path.join(FEAS, "GSE243639_UMAP_coordinates.xlsx")
CLINICAL = os.path.join(FEAS, "GSE243639_Clinical_data.csv.gz")
TARGETS = ["TH", "SLC6A3", "DDC", "SLC18A2"]
RESERVED = ["PITX3", "FOXA2", "EN1", "LMX1B", "KCNJ6"]
MOTHER_POOL = ["SNAP25", "SYT1", "RBFOX3"]
EXTRA_EXCLUDE = ["NR4A2"]
EXCLUDE = set(TARGETS + RESERVED + MOTHER_POOL + EXTRA_EXCLUDE)


def read_workbook():
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    with zipfile.ZipFile(WORKBOOK) as z:
        root = ET.fromstring(z.read("xl/sharedStrings.xml"))
        ss = ["".join(t.text or "" for t in si.iter(ns + "t")) for si in root]

        def sheet_rows(name):
            out = []
            with z.open(name) as f:
                for ev, el in ET.iterparse(f, events=("end",)):
                    if el.tag == ns + "row":
                        vals = []
                        for c in el.findall(ns + "c"):
                            v = c.find(ns + "v")
                            txt = "" if v is None else v.text
                            if c.attrib.get("t") == "s" and txt:
                                txt = ss[int(txt)]
                            vals.append(txt)
                        out.append(vals)
                        el.clear()
            header = out[0]
            return [dict(zip(header, r)) for r in out[1:]]

        high = sheet_rows("xl/worksheets/sheet1.xml")
        neurons = sheet_rows("xl/worksheets/sheet4.xml")
    return high, {r["CELL_ID"]: r["IDENT"] for r in neurons}, {r["CELL_ID"]: r["CLUSTER"] for r in neurons}


def read_clinical():
    with gzip.open(CLINICAL, "rt", encoding="utf-8-sig", errors="replace", newline="") as f:
        lines = f.readlines()
    idx = next(i for i, l in enumerate(lines) if l.startswith("N;"))
    return {r["Sample ID"]: r for r in csv.DictReader(lines[idx:], delimiter=";")}


def percentile_from_values(x, sorted_bg):
    if x <= 0:
        return 0.0
    left = int(np.searchsorted(sorted_bg, x, side="left"))
    right = int(np.searchsorted(sorted_bg, x, side="right"))
    return (left + 0.5 * (right - left)) / (len(sorted_bg) + 1.0)


def main():
    started = time.time()
    pool_genes = np.load(os.path.join(RES, "rank_pool_genes.npy"), allow_pickle=True).astype(str)
    pool_lookup = {g: j for j, g in enumerate(pool_genes)}
    high, sublabel, cluster = read_workbook()
    clinical = read_clinical()
    print(f"workbook high={len(high)} subclustered neurons={len(sublabel)}", flush=True)

    with gzip.open(COUNT_GZ, "rt", encoding="utf-8", errors="replace", newline="") as f:
        header = next(csv.reader([f.readline()]))
    matrix_ids = [re.sub(r"\.(\d+)$", r"-\1", x) for x in header[1:]]
    workbook_ids = [r["CELL_ID"] for r in high]
    if matrix_ids != workbook_ids:
        raise RuntimeError("matrix header and workbook CELL_ID order do not match")
    print("header matches workbook exactly after '.' -> '-' normalization", flush=True)

    selected_pos = [i for i, r in enumerate(high) if r["IDENT"] == "Neurons"]
    selected_ids = [workbook_ids[i] for i in selected_pos]
    n_cells = len(selected_ids)
    n_total_cells = len(matrix_ids)
    print(f"selected Neurons={n_cells}; reading selected columns from {n_total_cells}", flush=True)

    usecols = [0] + [p + 1 for p in selected_pos]
    coo_rows = []
    coo_cols = []
    coo_data = []
    gene_names = []
    offset = 0
    reader = pd.read_csv(
        COUNT_GZ,
        compression="gzip",
        engine="c",
        chunksize=150,
        usecols=usecols,
        index_col=0,
        low_memory=False,
    )
    t_last = time.time()
    for ci, chunk in enumerate(reader):
        names = chunk.index.astype(str).to_numpy()
        if len(gene_names) == 0:
            print("first genes", names[:5].tolist(), "chunk shape", chunk.shape, "dtypes", chunk.dtypes.iloc[0], flush=True)
        arr = chunk.to_numpy()
        rr, cc = np.nonzero(arr)
        if len(rr):
            coo_rows.append(cc.astype(np.int32))
            coo_cols.append((rr + offset).astype(np.int32))
            coo_data.append(arr[rr, cc].astype(np.float32))
        gene_names.extend(names.tolist())
        offset += len(names)
        if (ci + 1) % 25 == 0 or (time.time() - t_last) > 20:
            print(
                f" genes={offset} elapsed={time.time()-started:.1f}s "
                f"nnz_so_far={sum(len(x) for x in coo_rows)}",
                flush=True,
            )
            t_last = time.time()

    genes = np.array(gene_names, dtype=object)
    raw = sparse.coo_matrix(
        (
            np.concatenate(coo_data),
            (np.concatenate(coo_rows), np.concatenate(coo_cols)),
        ),
        shape=(n_cells, len(genes)),
        dtype=np.float32,
    ).tocsr()
    raw.sum_duplicates()
    np.save(os.path.join(RES, "discovery_genes.npy"), genes)
    raw.sort_indices()
    print(f"raw neuronal CSR shape={raw.shape} nnz={raw.nnz}", flush=True)

    first = {}
    for i, g in enumerate(genes):
        if g not in first:
            first[g] = i
    missing_pool = [g for g in pool_genes if g not in first]
    missing_targets = [g for g in TARGETS if g not in first]
    if missing_targets:
        raise RuntimeError("missing target genes: " + str(missing_targets))
    pool_map = np.full(len(genes), -1, dtype=np.int32)
    for g, col in pool_lookup.items():
        if g in first:
            pool_map[first[g]] = col
    target_idx = np.array([first[g] for g in TARGETS], dtype=np.int64)
    excluded_bool = np.array([(g in EXCLUDE) or g.startswith("MT-") for g in genes])

    out_rows = []
    out_cols = []
    out_data = []
    indptr = [0]
    target_pct = np.zeros((n_cells, 4), dtype=np.float32)
    target_counts = np.zeros((n_cells, 4), dtype=np.float32)
    rp, rd = raw.indptr, raw.indices
    rv = raw.data
    for i in range(n_cells):
        a, b = int(rp[i]), int(rp[i + 1])
        inds = rd[a:b]
        vals = rv[a:b]
        bg_mask = ~excluded_bool[inds]
        sorted_bg = np.sort(vals[bg_mask])
        n_bg = len(sorted_bg)
        for j, gi in enumerate(target_idx):
            pos = int(np.searchsorted(inds, gi))
            if pos < len(inds) and inds[pos] == gi:
                x = float(vals[pos])
                target_counts[i, j] = x
                target_pct[i, j] = percentile_from_values(x, sorted_bg)
        pm = pool_map[inds]
        sel = pm >= 0
        cols = pm[sel]
        cv = vals[sel]
        left = np.searchsorted(sorted_bg, cv, side="left")
        right = np.searchsorted(sorted_bg, cv, side="right")
        ranks = ((left + 0.5 * (right - left)) / (n_bg + 1.0)).astype(np.float32)
        order = np.argsort(cols)
        cols = cols[order]
        ranks = ranks[order]
        out_cols.append(cols.astype(np.int32))
        out_data.append(ranks)
        indptr.append(indptr[-1] + len(cols))
        if (i + 1) % 1000 == 0:
            print(f" ranked cells {i+1}/{n_cells} elapsed={time.time()-started:.1f}s", flush=True)

    X = sparse.csr_matrix(
        (np.concatenate(out_data), np.concatenate(out_cols), np.array(indptr, dtype=np.int64)),
        shape=(n_cells, len(pool_genes)),
        dtype=np.float32,
    )
    n_count = np.asarray(raw.sum(axis=1)).ravel().astype(np.float32)
    n_feature = np.diff(raw.indptr).astype(np.int32)
    sub = np.array([sublabel.get(cid, "") for cid in selected_ids], dtype=object)
    sub_cluster = np.array([cluster.get(cid, "") for cid in selected_ids], dtype=object)
    donor_ids = np.array([cid.split("_")[0] for cid in selected_ids], dtype=object)
    diagnosis = np.array([("PD" if clinical[d]["Clinical diagnosis"] == "Parkinson's" else "CTRL") for d in donor_ids], dtype=object)
    np.savez_compressed(
        os.path.join(RES, "discovery_neuron_design.npz"),
        X_data=X.data,
        X_indices=X.indices,
        X_indptr=X.indptr,
        X_shape=X.shape,
        target_percentiles=target_pct,
        target_counts=target_counts,
        cell_ids=np.array(selected_ids, dtype=object),
        donor_ids=donor_ids,
        diagnosis=diagnosis,
        author_sublabel=sub,
        author_subcluster=sub_cluster,
        n_count=n_count,
        n_feature=n_feature,
    )
    summary = {
        "n_high_level_total": len(high),
        "n_neurons_selected": n_cells,
        "n_genes_discovery": len(genes),
        "nnz_raw_neurons": int(raw.nnz),
        "nnz_rank_features": int(X.nnz),
        "mean_nonzero_pool_per_neuron": float(X.nnz / n_cells),
        "missing_pool_genes": missing_pool,
        "target_nonzero": {TARGETS[j]: int((target_counts[:, j] > 0).sum()) for j in range(4)},
        "target_mean_positive_pool_percentile": {
            TARGETS[j]: float(target_pct[target_pct[:, j] > 0, j].mean()) if np.any(target_pct[:, j] > 0) else None
            for j in range(4)
        },
        "author_sublabel_counts": pd.Series(sub).value_counts().to_dict(),
        "donor_counts": pd.Series(donor_ids).value_counts().sort_index().to_dict(),
        "n_count_summary": np.quantile(n_count, [0, 0.25, 0.5, 0.75, 1]).tolist(),
        "n_feature_summary": np.quantile(n_feature, [0, 0.25, 0.5, 0.75, 1]).tolist(),
        "seconds": round(time.time() - started, 1),
    }
    with open(os.path.join(RES, "discovery_parse_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print("DONE", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
