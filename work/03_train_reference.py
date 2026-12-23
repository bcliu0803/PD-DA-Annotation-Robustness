#!/usr/bin/env python3
"""Train provisional donor-balanced A/B annotation models on the 8 controls."""
import argparse
import json
import os
import time
import numpy as np
from scipy import sparse
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "work", "results")
MODELS = os.path.join(ROOT, "work", "models")
LOGS = os.path.join(ROOT, "work", "logs")
FEATURE_MODE = os.environ.get("FEATURE_MODE", "all")
os.makedirs(MODELS, exist_ok=True)
os.makedirs(LOGS, exist_ok=True)


def load_design():
    design_file = "pc_reference_design.npz" if FEATURE_MODE == "pc" else "reference_design.npz"
    d = np.load(os.path.join(RES, design_file), allow_pickle=True)
    shape = tuple(int(x) for x in d["X_shape"])
    X = sparse.csr_matrix((d["X_data"], d["X_indices"], d["X_indptr"]), shape=shape)
    X.sort_indices()
    raw_donor = d["donor_idx"].astype(np.int16)
    # CELLxGENE category codes for control donors are [5,6,7,8,9,15,16,17]
    # in the same order as reference_gene_stats.npz. Remap to contiguous 0..7.
    remap = np.full(256, -1, dtype=np.int16)
    for new, old in enumerate([5, 6, 7, 8, 9, 15, 16, 17]):
        remap[old] = new
    donor_idx = remap[raw_donor]
    if np.any(donor_idx < 0):
        raise RuntimeError("unmapped control donor code")
    return {
        "X": X,
        "targets": d["target_percentiles"].astype(np.float32),
        "labels": d["labels"].astype(np.int8),
        "donor_idx": donor_idx.astype(np.int8),
        "donors": d["donors"].astype(str),
        "target_names": d["target_names"].astype(str),
    }


def select_columns(pool_genes, stats, held_donor, topk, available_mask=None):
    genes = stats["genes"].astype(str)
    lookup = {g: i for i, g in enumerate(genes)}
    orig = np.array([lookup[g] for g in pool_genes], dtype=np.int64)
    train_donors = [d for d in range(8) if d != held_donor]
    rate_da = stats["detect_da"][:, orig] / stats["n_da"][:, None]
    rate_nd = stats["detect_nd"][:, orig] / stats["n_nd"][:, None]
    score = np.maximum(rate_da[train_donors].mean(axis=0), rate_nd[train_donors].mean(axis=0))
    if available_mask is not None:
        score = np.where(available_mask, score, -1.0)
    return np.argsort(score)[::-1][:topk].astype(np.int32), score


def select_training_rows(labels, donor_idx, held_donor, cap, seed):
    rng = np.random.default_rng(seed)
    chosen = []
    counts = {}
    for cls in (0, 1):
        for d in range(8):
            if d == held_donor:
                continue
            idx = np.flatnonzero((labels == cls) & (donor_idx == d))
            if len(idx) > cap:
                idx = np.sort(rng.choice(idx, size=cap, replace=False))
            chosen.append(idx)
            counts[(d, cls)] = len(idx)
    rows = np.concatenate(chosen).astype(np.int64)
    n_total = len(rows)
    weights = np.empty(n_total, dtype=np.float64)
    cursor = 0
    for cls in (0, 1):
        for d in range(8):
            if d == held_donor:
                continue
            n = counts[(d, cls)]
            weights[cursor : cursor + n] = n_total / (16.0 * n)
            cursor += n
    return rows, weights, counts


def fit_model(Xbase, targets, labels, rows, weights, alpha, max_iter, seed):
    Xtr = Xbase[rows]
    clf = SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=alpha,
        fit_intercept=True,
        max_iter=max_iter,
        tol=1e-4,
        learning_rate="optimal",
        average=True,
        shuffle=True,
        random_state=seed,
    )
    t0 = time.time()
    clf.fit(Xtr, labels[rows], sample_weight=weights)
    elapsed = time.time() - t0
    return clf, elapsed


def evaluate(y, score, alpha, method, donor_idx, held):
    out = {
        "alpha": alpha,
        "method": method,
        "auroc": float(roc_auc_score(y, score)),
        "auprc": float(average_precision_score(y, score)),
        "score_mean_DA": float(score[y == 1].mean()),
        "score_mean_nonDA": float(score[y == 0].mean()),
        "thresholds": {},
    }
    for spec in (0.95, 0.99):
        thr = float(np.quantile(score[y == 0], spec))
        pred = (score >= thr).astype(np.int8)
        out["thresholds"][str(spec)] = {
            "threshold": thr,
            "DA_recall": float(pred[y == 1].mean()),
            "nonDA_specificity": float((1 - pred[y == 0]).mean()),
            "macro_F1": float(f1_score(y, pred, average="macro")),
        }
    pred05 = (score >= 0.0).astype(np.int8)
    out["thresholds"]["0.5"] = {
        "threshold": 0.0,
        "DA_recall": float(pred05[y == 1].mean()),
        "nonDA_specificity": float((1 - pred05[y == 0]).mean()),
        "macro_F1": float(f1_score(y, pred05, average="macro")),
    }
    m = donor_idx == held
    for cls, name in ((1, "DA"), (0, "nonDA")):
        mm = m & (y == cls)
        out[f"heldout_{name}_n"] = int(mm.sum())
        out[f"heldout_{name}_score_mean"] = float(score[mm].mean())
        out[f"heldout_{name}_score_median"] = float(np.median(score[mm]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=1e-5)
    ap.add_argument("--cap", type=int, default=2000)
    ap.add_argument("--topk", type=int, default=3000)
    ap.add_argument("--max-iter", type=int, default=25)
    ap.add_argument("--folds", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--common-only", action="store_true")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    tag = args.tag or f"a{args.alpha:g}_k{args.topk}_cap{args.cap}"
    outdir = os.path.join(MODELS, tag)
    os.makedirs(outdir, exist_ok=True)
    started = time.time()
    print("loading design", flush=True)
    D = load_design()
    X, targets, labels, donor_idx = D["X"], D["targets"], D["labels"], D["donor_idx"]
    print(
        f"loaded X={X.shape} nnz={X.nnz} labels={np.bincount(labels).tolist()} "
        f"targets_nonzero={(targets>0).sum(axis=0).tolist()}",
        flush=True,
    )
    pool_file = "pc_pool_genes.npy" if FEATURE_MODE == "pc" else "rank_pool_genes.npy"
    pool_genes = np.load(os.path.join(RES, pool_file), allow_pickle=True).astype(str)
    available_mask = None
    if FEATURE_MODE == "pc":
        available_mask = np.load(os.path.join(RES, "pc_pool_available_mask.npy"))
        print(f"protein-coding common coverage: {available_mask.sum()}/{len(available_mask)} pool genes", flush=True)
    elif args.common_only:
        discovery_genes = set(np.load(os.path.join(RES, "discovery_genes.npy"), allow_pickle=True).astype(str))
        available_mask = np.array([g in discovery_genes for g in pool_genes], dtype=bool)
        print(f"common gene coverage: {available_mask.sum()}/{len(available_mask)} pool genes", flush=True)
    raw_stats = np.load(os.path.join(RES, "reference_gene_stats.npz"), allow_pickle=True)
    if FEATURE_MODE == "pc":
        raw_idx = np.load(os.path.join(RES, "pc_pool_reference_rawidx.npy")).astype(np.int64)
        stats = {
            "genes": pool_genes,
            "detect_da": raw_stats["detect_da"][:, raw_idx],
            "detect_nd": raw_stats["detect_nd"][:, raw_idx],
            "n_da": raw_stats["n_da"],
            "n_nd": raw_stats["n_nd"],
        }
    else:
        stats = raw_stats
    folds = [int(x) for x in args.folds.split(",") if x != ""]
    metrics = []

    for held in folds:
        fold_started = time.time()
        cols, _ = select_columns(pool_genes, stats, held, args.topk, available_mask=available_mask)
        rows, weights, counts = select_training_rows(labels, donor_idx, held, args.cap, seed=100 + held)
        test_rows = np.flatnonzero(donor_idx == held)
        Xbase = X[:, cols]
        print(
            f"\nFOLD held={D['donors'][held]} rows_train={len(rows)} rows_test={len(test_rows)} "
            f"cols={len(cols)} weights[min,mean,max]=[{weights.min():.3f},{weights.mean():.3f},{weights.max():.3f}]",
            flush=True,
        )
        scores_fold = {}
        for method in ("B", "A"):
            if method == "B":
                Xmethod = Xbase
            else:
                Xmethod = sparse.hstack(
                    [Xbase, sparse.csr_matrix(targets[:, :])], format="csr"
                )
            clf, elapsed = fit_model(
                Xmethod,
                targets,
                labels,
                rows,
                weights,
                args.alpha,
                args.max_iter,
                seed=20261221,
            )
            score = clf.decision_function(Xmethod[test_rows]).astype(np.float32)
            scores_fold[method] = score
            # Use a local donor vector of zeros because this call evaluates one held-out donor.
            met = evaluate(labels[test_rows], score, args.alpha, method, np.zeros(len(test_rows), dtype=np.int8), 0)
            met["held_donor"] = D["donors"][held]
            met["held_donor_index"] = held
            met["n_iter"] = int(np.max(clf.n_iter_))
            met["fit_seconds"] = round(elapsed, 2)
            met["training_rows"] = int(len(rows))
            met["topk"] = args.topk
            met["cap"] = args.cap
            metrics.append(met)
            print(
                f" {method}: n_iter={met['n_iter']} time={elapsed:.1f}s AUROC={met['auroc']:.4f} "
                f"AUPRC={met['auprc']:.4f} spec95: sens={met['thresholds']['0.95']['DA_recall']:.3f} "
                f"F1={met['thresholds']['0.95']['macro_F1']:.3f}",
                flush=True,
            )
        np.savez_compressed(
            os.path.join(outdir, f"oof_fold_{held}.npz"),
            rows=test_rows,
            labels=labels[test_rows],
            donor_idx=donor_idx[test_rows],
            score_B=scores_fold["B"],
            score_A=scores_fold["A"],
        )
        print(f" fold done in {time.time()-fold_started:.1f}s", flush=True)
        with open(os.path.join(outdir, "metrics_partial.json"), "w", encoding="utf-8") as fh:
            json.dump(metrics, fh, ensure_ascii=False, indent=2)

    if args.final:
        print("\nTraining FINAL models on all 8 controls", flush=True)
        cols, _ = select_columns(pool_genes, stats, held_donor=None, topk=args.topk, available_mask=available_mask)
        # select_training_rows excludes held_donor; use a sentinel impossible donor so all 8 remain
        rows, weights, counts = select_training_rows(labels, donor_idx, held_donor=99, cap=args.cap, seed=20261221)
        Xbase = X[:, cols]
        final = {"cols": cols, "rows": rows, "weights": weights.astype(np.float32)}
        for method in ("B", "A"):
            Xmethod = Xbase if method == "B" else sparse.hstack([Xbase, sparse.csr_matrix(targets)], format="csr")
            clf, elapsed = fit_model(
                Xmethod, targets, labels, rows, weights, args.alpha, args.max_iter, seed=20261221
            )
            coef = clf.coef_.ravel().astype(np.float32)
            final[f"coef_{method}"] = coef
            final[f"intercept_{method}"] = np.array([clf.intercept_[0]], dtype=np.float32)
            final[f"n_iter_{method}"] = np.array([int(np.max(clf.n_iter_))], dtype=np.int32)
            print(f" final {method}: n_iter={final[f'n_iter_{method}'][0]} time={elapsed:.1f}s coef_norm={np.linalg.norm(coef):.4f}", flush=True)
        np.savez_compressed(os.path.join(outdir, "final_models.npz"), **final)

    with open(os.path.join(outdir, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, ensure_ascii=False, indent=2)
    with open(os.path.join(outdir, "run_info.json"), "w", encoding="utf-8") as fh:
        json.dump({**vars(args), "tag": tag, "seconds": round(time.time() - started, 1)}, fh, indent=2)
    print("DONE", tag, f"{time.time()-started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
