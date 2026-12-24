#!/usr/bin/env python3
"""Donor-nested validation of the reference DA classifier."""

from __future__ import annotations

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
import gc
import json
from pathlib import Path
import time

import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import average_precision_score, roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "work/results"
REF = ROOT / "work/data/reference"
OUT = ROOT / "work/models/nested_reference_validation_v1"
HGNC = REF / "hgnc_complete_set.txt"
FILES = [
    ("DA", REF / "GSE178265_DA.stable.h5ad"),
    ("nonDA", REF / "GSE178265_nonDA.stable.h5ad"),
]
TARGETS = ["TH", "SLC6A3", "DDC", "SLC18A2"]
EXCLUDE = set(
    TARGETS
    + ["PITX3", "FOXA2", "EN1", "LMX1B", "KCNJ6", "SNAP25", "SYT1", "RBFOX3", "NR4A2"]
)
ALPHAS = [1e-5, 1e-4, 1e-3]
FIXED_ALPHA = 1e-4
TOP_POOL = 8000
TOP_K = 3000
CAP = 2000
MAX_ITER = 80
INNER_MAX_ITER = 40
DONOR_CODES = [5, 6, 7, 8, 9, 15, 16, 17]


def decode(values):
    return np.array(
        [v.decode() if isinstance(v, (bytes, np.bytes_)) else str(v) for v in values],
        dtype=object,
    )


def hgnc_mapping():
    table = pd.read_csv(HGNC, sep="\t", dtype=str, low_memory=False)
    pc = table[table["locus_group"] == "protein-coding gene"].copy()
    approved = set(pc["symbol"].dropna())
    aliases = collections.defaultdict(set)
    for _, row in pc.iterrows():
        for column in ("alias_symbol", "prev_symbol"):
            if pd.notna(row[column]):
                for symbol in str(row[column]).split("|"):
                    symbol = symbol.strip()
                    if symbol and symbol not in approved:
                        aliases[symbol].add(row["symbol"])
    unique = {key: next(iter(value)) for key, value in aliases.items() if len(value) == 1}
    return approved, lambda gene: gene if gene in approved else unique.get(gene)


def percentile(value, sorted_background):
    if value <= 0:
        return 0.0
    left = int(np.searchsorted(sorted_background, value, side="left"))
    right = int(np.searchsorted(sorted_background, value, side="right"))
    return (left + 0.5 * (right - left)) / (len(sorted_background) + 1.0)


def make_fold_pool(stats, training_donors, available_symbols):
    raw_genes = stats["genes"].astype(str)
    approved, mapper = hgnc_mapping()
    approved_raw = np.array([mapper(gene) for gene in raw_genes], dtype=object)
    eligible_name = np.array(
        [
            (name is not None)
            and name in available_symbols
            and name not in EXCLUDE
            and not name.startswith("MT-")
            and not name.startswith("RPL")
            and not name.startswith("RPS")
            for name in approved_raw
        ],
        dtype=bool,
    )
    detection = (
        stats["detect_da"][training_donors].sum(axis=0)
        + stats["detect_nd"][training_donors].sum(axis=0)
    )
    best = {}
    for index, eligible in enumerate(eligible_name):
        if eligible:
            symbol = approved_raw[index]
            if symbol not in best or detection[index] > detection[best[symbol]]:
                best[symbol] = index
    best_indices = np.array(list(best.values()), dtype=np.int64)
    rate_da = stats["detect_da"][:, best_indices] / stats["n_da"][:, None]
    rate_nd = stats["detect_nd"][:, best_indices] / stats["n_nd"][:, None]
    score = np.maximum(
        rate_da[training_donors].mean(axis=0),
        rate_nd[training_donors].mean(axis=0),
    )
    order = np.argsort(score)[::-1][:TOP_POOL]
    raw_indices = best_indices[order]
    symbols = approved_raw[raw_indices].astype(str)
    return raw_indices, symbols, eligible_name


def build_fold_design(raw_pool, eligible_raw):
    raw_pool = np.asarray(raw_pool, dtype=np.int64)
    pool_map = np.full(len(eligible_raw), -1, dtype=np.int32)
    for column, raw_index in enumerate(raw_pool):
        pool_map[raw_index] = column
    with h5py.File(FILES[0][1], "r") as handle:
        raw_genes = decode(handle["var/feature_name/categories"][:])
        names = raw_genes[handle["var/feature_name/codes"][:]]
    target_indices = np.array(
        [int(np.where(names == target)[0][0]) for target in TARGETS], dtype=np.int64
    )
    all_chunks, target_chunks, labels, donor_chunks = [], [], [], []
    for class_name, file_path in FILES:
        class_label = 1 if class_name == "DA" else 0
        with h5py.File(file_path, "r") as handle:
            donor_categories = decode(handle["obs/donor_id/categories"][:])
            donor_codes = handle["obs/donor_id/codes"][:]
            disease_categories = decode(handle["obs/disease/categories"][:])
            disease_codes = handle["obs/disease/codes"][:]
            controls = np.array(
                [disease_categories[code] == "normal" for code in disease_codes],
                dtype=bool,
            )
            n_controls = int(controls.sum())
            if not controls[:n_controls].all():
                raise RuntimeError("Control rows are not contiguous at the start of the H5AD")
            indptr = handle["X/indptr"][:]
            data_ds, indices_ds = handle["X/data"], handle["X/indices"]
            cursor = 0
            while cursor < n_controls:
                stop = min(n_controls, cursor + 1500)
                rows, cols, values, local_ptr = [], [], [], [0]
                target_chunk = np.zeros((stop - cursor, 4), dtype=np.float32)
                for local_row, row in enumerate(range(cursor, stop)):
                    start, end = int(indptr[row]), int(indptr[row + 1])
                    indices = indices_ds[start:end].astype(np.int64, copy=False)
                    counts = data_ds[start:end].astype(np.float32, copy=False)
                    background_mask = eligible_raw[indices]
                    sorted_background = np.sort(counts[background_mask])
                    for target_no, target_index in enumerate(target_indices):
                        position = int(np.searchsorted(indices, target_index))
                        if position < len(indices) and indices[position] == target_index:
                            target_chunk[local_row, target_no] = percentile(
                                float(counts[position]), sorted_background
                            )
                    mapped = pool_map[indices]
                    selected = mapped >= 0
                    selected_columns, selected_counts = mapped[selected], counts[selected]
                    left = np.searchsorted(sorted_background, selected_counts, side="left")
                    right = np.searchsorted(sorted_background, selected_counts, side="right")
                    ranks = (
                        (left + 0.5 * (right - left))
                        / (len(sorted_background) + 1.0)
                    ).astype(np.float32)
                    order = np.argsort(selected_columns)
                    rows.append(local_row)
                    cols.append(selected_columns[order].astype(np.int32))
                    values.append(ranks[order])
                chunk = sparse.csr_matrix(
                    (
                        np.concatenate(values),
                        (
                            np.concatenate(
                                [
                                    np.full(len(column), row_index, dtype=np.int32)
                                    for row_index, column in enumerate(cols)
                                ]
                            ),
                            np.concatenate(cols),
                        ),
                    ),
                    shape=(stop - cursor, TOP_POOL),
                    dtype=np.float32,
                )
                all_chunks.append(chunk)
                target_chunks.append(target_chunk)
                labels.append(np.full(stop - cursor, class_label, dtype=np.int8))
                raw_donor = donor_codes[cursor:stop]
                remap = np.full(256, -1, dtype=np.int16)
                for new, old in enumerate(DONOR_CODES):
                    remap[old] = new
                donor_chunks.append(remap[raw_donor])
                cursor = stop
    design = sparse.vstack(all_chunks, format="csr")
    design.sort_indices()
    return (
        design,
        np.vstack(target_chunks),
        np.concatenate(labels),
        np.concatenate(donor_chunks).astype(np.int8),
    )


def select_columns(pool_raw, stats, training_donors, topk=TOP_K):
    rate_da = stats["detect_da"][:, pool_raw] / stats["n_da"][:, None]
    rate_nd = stats["detect_nd"][:, pool_raw] / stats["n_nd"][:, None]
    score = np.maximum(
        rate_da[training_donors].mean(axis=0),
        rate_nd[training_donors].mean(axis=0),
    )
    return np.argsort(score)[::-1][:topk].astype(np.int32)


def select_rows(labels, donors, training_donors, seed):
    rng = np.random.default_rng(seed)
    chosen, counts = [], {}
    for label in (0, 1):
        for donor in training_donors:
            indices = np.flatnonzero((labels == label) & (donors == donor))
            if len(indices) > CAP:
                indices = np.sort(rng.choice(indices, CAP, replace=False))
            chosen.append(indices)
            counts[(donor, label)] = len(indices)
    rows = np.concatenate(chosen)
    weights = np.empty(len(rows), dtype=float)
    cursor = 0
    for label in (0, 1):
        for donor in training_donors:
            n = counts[(donor, label)]
            weights[cursor : cursor + n] = len(rows) / (2.0 * len(training_donors) * n)
            cursor += n
    return rows, weights


def fit_score(
    X, targets, labels, rows, weights, columns, alpha, test_rows, method, max_iter=MAX_ITER
):
    train_base = X[rows][:, columns]
    test_base = X[test_rows][:, columns]
    if method == "A":
        train_base = sparse.hstack(
            [train_base, sparse.csr_matrix(targets[rows])], format="csr"
        )
        test_base = sparse.hstack(
            [test_base, sparse.csr_matrix(targets[test_rows])], format="csr"
        )
    model = SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=alpha,
        fit_intercept=True,
        max_iter=max_iter,
        tol=1e-4,
        learning_rate="optimal",
        average=True,
        shuffle=True,
        random_state=20261221,
    )
    started = time.time()
    model.fit(train_base, labels[rows], sample_weight=weights)
    score = model.decision_function(test_base).astype(np.float32)
    return score, time.time() - started, int(np.max(model.n_iter_))


def metrics(labels, score):
    pred = score >= 0
    return {
        "auroc": float(roc_auc_score(labels, score)),
        "auprc": float(average_precision_score(labels, score)),
        "da_recall": float(pred[labels == 1].mean()),
        "non_da_specificity": float((~pred[labels == 0]).mean()),
        "n_cells": int(len(labels)),
        "n_da": int((labels == 1).sum()),
        "n_non_da": int((labels == 0).sum()),
    }


def run_outer(held, stats, approved_raw, available_symbols):
    fold_file = OUT / f"fold_{held}.npz"
    info_file = OUT / f"fold_{held}.json"
    if fold_file.exists() and info_file.exists():
        print(f"outer {held}: checkpoint exists, skipping", flush=True)
        return json.loads(info_file.read_text(encoding="utf-8"))
    outer_training = [d for d in range(8) if d != held]
    raw_pool, pool_symbols, eligible_raw = make_fold_pool(
        stats, outer_training, available_symbols
    )
    X, targets, labels, donors = build_fold_design(raw_pool, eligible_raw)
    print(
        f"outer {held}: design {X.shape}, nnz={X.nnz}, pool={len(raw_pool)}",
        flush=True,
    )
    inner_detail = []
    inner_alpha = {}
    for method in ("A", "B"):
        alpha_scores = {alpha: [] for alpha in ALPHAS}
        for inner_held in outer_training:
            inner_training = [d for d in outer_training if d != inner_held]
            columns = select_columns(raw_pool, stats, inner_training)
            rows, weights = select_rows(
                labels, donors, inner_training, seed=100 + inner_held
            )
            test_rows = np.flatnonzero(donors == inner_held)
            def inner_fit(alpha):
                return alpha, *fit_score(
                    X,
                    targets,
                    labels,
                    rows,
                    weights,
                    columns,
                    alpha,
                    test_rows,
                    method,
                    max_iter=INNER_MAX_ITER,
                )

            with ThreadPoolExecutor(max_workers=3) as executor:
                alpha_results = list(executor.map(inner_fit, ALPHAS))
            for alpha, score, seconds, iterations in alpha_results:
                fold_metrics = metrics(labels[test_rows], score)
                alpha_scores[alpha].append(fold_metrics["auroc"])
                inner_detail.append(
                    {
                        "method": method,
                        "inner_held": inner_held,
                        "alpha": alpha,
                        "seconds": seconds,
                        "iterations": iterations,
                        **fold_metrics,
                    }
                )
                print(
                    f"outer {held} inner {method} val={inner_held} alpha={alpha:g} "
                    f"AUROC={fold_metrics['auroc']:.6f} ({seconds:.1f}s)",
                    flush=True,
                )
        mean_scores = {
            alpha: float(np.mean(values)) for alpha, values in alpha_scores.items()
        }
        chosen = max(ALPHAS, key=lambda alpha: (mean_scores[alpha], -alpha))
        inner_alpha[method] = chosen
        print(
            f"outer {held} {method}: inner means={mean_scores}, chosen={chosen:g}",
            flush=True,
        )
    columns = select_columns(raw_pool, stats, outer_training)
    rows, weights = select_rows(labels, donors, outer_training, seed=100 + held)
    test_rows = np.flatnonzero(donors == held)
    scores = {}
    fit_info = {}
    for method in ("A", "B"):
        for workflow, alpha in [
            ("corrected_fixed", FIXED_ALPHA),
            ("nested", inner_alpha[method]),
        ]:
            key = f"{workflow}_{method}"
            if workflow == "nested" and alpha == FIXED_ALPHA:
                scores[key] = scores[f"corrected_fixed_{method}"]
                fit_info[key] = fit_info[f"corrected_fixed_{method}"]
            else:
                score, seconds, iterations = fit_score(
                    X,
                    targets,
                    labels,
                    rows,
                    weights,
                    columns,
                    alpha,
                    test_rows,
                    method,
                )
                scores[key] = score
                fit_info[key] = {
                    "alpha": alpha,
                    "seconds": seconds,
                    "iterations": iterations,
                    "metrics": metrics(labels[test_rows], score),
                }
                print(
                    f"outer {held} {workflow} {method}: alpha={alpha:g} "
                    f"AUROC={fit_info[key]['metrics']['auroc']:.6f}",
                    flush=True,
                )
    info = {
        "outer_held": held,
        "outer_training": outer_training,
        "n_pool": int(len(raw_pool)),
        "n_columns": int(len(columns)),
        "inner_alpha": inner_alpha,
        "fit_info": fit_info,
        "inner_detail": inner_detail,
    }
    np.savez_compressed(
        fold_file,
        rows=test_rows,
        labels=labels[test_rows],
        donor_idx=donors[test_rows],
        **scores,
    )
    info_file.write_text(json.dumps(info, indent=2), encoding="utf-8")
    del X, targets
    gc.collect()
    return info


def summarize():
    pooled = {}
    for workflow in ("corrected_fixed", "nested"):
        for method in ("A", "B"):
            key = f"{workflow}_{method}"
            scores = np.full(62544, np.nan, dtype=np.float32)
            labels = np.full(62544, -1, dtype=np.int8)
            for held in range(8):
                data = np.load(OUT / f"fold_{held}.npz")
                rows = data["rows"]
                scores[rows] = data[key]
                labels[rows] = data["labels"]
            if np.isnan(scores).any() or (labels < 0).any():
                raise RuntimeError(f"Incomplete OOF coverage for {key}")
            pooled[key] = metrics(labels, scores)
    # Script 55 computes the original baseline directly from its out-of-fold scores.
    summary = {"pooled": pooled}
    (OUT / "pooled_metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outer", type=int, default=None)
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.summary_only:
        summarize()
        return
    stats = np.load(RES / "reference_gene_stats.npz", allow_pickle=True)
    approved, mapper = hgnc_mapping()
    raw_genes = stats["genes"].astype(str)
    available_symbols = approved & set(
        np.load(RES / "discovery_genes.npy", allow_pickle=True).astype(str)
    ) & set(np.load(RES / "external_genes.npy", allow_pickle=True).astype(str))
    outer_folds = range(8) if args.outer is None else [args.outer]
    for held in outer_folds:
        run_outer(held, stats, mapper, available_symbols)
    if len(list(OUT.glob("fold_*.npz"))) == 8:
        summarize()


if __name__ == "__main__":
    main()
