#!/usr/bin/env python3
"""Apply the frozen reference A/B models to GSE243639 neurons and estimate
donor-level label proportions and the primary sensitivity contrast Δ."""
import csv
import json
import os
import numpy as np
import pandas as pd
from scipy import sparse, stats
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "work", "results")
MODEL_TAG = os.environ.get("MODEL_TAG", "coverage_a1e-5")
OUT_PREFIX = os.environ.get("OUT_PREFIX", "")
DESIGN_MODE = os.environ.get("DESIGN_MODE", "all")
MODEL_DIR = os.path.join(ROOT, "work", "models", MODEL_TAG)
RNG_SEED = 20261221


def out_path(name):
    return os.path.join(RES, OUT_PREFIX + name)


def load_sparse_npz(path):
    z = np.load(path, allow_pickle=True)
    arr = sparse.csr_matrix((z["X_data"], z["X_indices"], z["X_indptr"]), shape=tuple(int(x) for x in z["X_shape"]))
    arr.sort_indices()
    return arr, z


def oof_reference_eval():
    ref_file = "pc_reference_design.npz" if DESIGN_MODE == "pc" else "reference_design.npz"
    d = np.load(os.path.join(RES, ref_file), allow_pickle=True)
    y = d["labels"].astype(np.int8)
    raw_d = d["donor_idx"].astype(np.int16)
    remap = {5: 0, 6: 1, 7: 2, 8: 3, 9: 4, 15: 5, 16: 6, 17: 7}
    donor = np.array([remap[int(x)] for x in raw_d], dtype=np.int8)
    donor_names = d["donors"].astype(str)
    scores = {m: np.full(len(y), np.nan, dtype=np.float32) for m in ("A", "B")}
    for held in range(8):
        z = np.load(os.path.join(MODEL_DIR, f"oof_fold_{held}.npz"))
        rows = z["rows"]
        scores["A"][rows] = z["score_A"]
        scores["B"][rows] = z["score_B"]
    out = {"n": int(len(y)), "n_DA": int((y == 1).sum()), "n_nonDA": int((y == 0).sum()), "methods": {}}
    thresholds_by_method = {}
    for m in ("B", "A"):
        s = scores[m]
        mm = {
            "auroc": float(roc_auc_score(y, s)),
            "auprc": float(average_precision_score(y, s)),
            "score_quantiles_nonDA": {
                str(q): float(np.quantile(s[y == 0], q)) for q in (0.5, 0.9, 0.95, 0.97, 0.99)
            },
            "operating_points": {},
        }
        thresholds_by_method[m] = {}
        for name, thr in [
            ("calibrated_logit_0", 0.0),
            ("specificity_95_pooled", float(np.quantile(s[y == 0], 0.95))),
            ("specificity_99_pooled", float(np.quantile(s[y == 0], 0.99))),
        ]:
            pred = (s >= thr).astype(np.int8)
            thresholds_by_method[m][name] = thr
            per_donor = {}
            for di in range(8):
                mask = donor == di
                yy, pp = y[mask], pred[mask]
                per_donor[donor_names[di]] = {
                    "DA_recall": float(pp[yy == 1].mean()) if np.any(yy == 1) else None,
                    "nonDA_specificity": float((1 - pp[yy == 0]).mean()) if np.any(yy == 0) else None,
                    "macro_F1": float(f1_score(yy, pp, average="macro")) if len(np.unique(yy)) == 2 else None,
                    "n_DA": int((yy == 1).sum()),
                    "n_nonDA": int((yy == 0).sum()),
                }
            mm["operating_points"][name] = {
                "threshold": thr,
                "DA_recall": float(pred[y == 1].mean()),
                "nonDA_specificity": float((1 - pred[y == 0]).mean()),
                "macro_F1": float(f1_score(y, pred, average="macro")),
                "confusion_TN_FP_FN_TP": np.bincount(2 * y + pred, minlength=4).astype(int).tolist(),
                "per_donor": per_donor,
            }
        out["methods"][m] = mm
    return out, thresholds_by_method


def welch_stats(pd_values, ctrl_values, rng, n_boot=5000, n_perm=20000):
    a = np.asarray(pd_values, float)
    b = np.asarray(ctrl_values, float)
    diff = float(a.mean() - b.mean())
    t, p = stats.ttest_ind(a, b, equal_var=False)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = float(np.sqrt(va + vb))
    df = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    tcrit = stats.t.ppf(0.975, df)
    boot = np.empty(n_boot)
    for k in range(n_boot):
        aa = rng.choice(a, size=len(a), replace=True)
        bb = rng.choice(b, size=len(b), replace=True)
        boot[k] = aa.mean() - bb.mean()
    perm = np.empty(n_perm)
    pooled = np.concatenate([a, b])
    for k in range(n_perm):
        rng.shuffle(pooled)
        perm[k] = pooled[: len(a)].mean() - pooled[len(a) :].mean()
    p_perm = (1 + np.sum(np.abs(perm) >= abs(diff))) / (n_perm + 1)
    return {
        "PD_mean": float(a.mean()),
        "CTRL_mean": float(b.mean()),
        "difference_PD_minus_CTRL": diff,
        "Welch_SE": se,
        "Welch_df": float(df),
        "Welch_t": float(t),
        "Welch_p_two_sided": float(p),
        "CI95_normal_t": [float(diff - tcrit * se), float(diff + tcrit * se)],
        "bootstrap_CI95_percentile": [float(x) for x in np.quantile(boot, [0.025, 0.975])],
        "permutation_p_two_sided": float(p_perm),
        "n_PD_donors": int(len(a)),
        "n_CTRL_donors": int(len(b)),
        "PD_SD": float(a.std(ddof=1)),
        "CTRL_SD": float(b.std(ddof=1)),
    }


def main():
    rng = np.random.default_rng(RNG_SEED)
    ref_eval, thresholds = oof_reference_eval()
    with open(out_path("reference_oof_evaluation.json"), "w", encoding="utf-8") as fh:
        json.dump(ref_eval, fh, ensure_ascii=False, indent=2)

    final = np.load(os.path.join(MODEL_DIR, "final_models.npz"))
    cols = final["cols"].astype(np.int32)
    design_file = "pc_discovery_design.npz" if DESIGN_MODE == "pc" else "discovery_neuron_design.npz"
    X, zd = load_sparse_npz(os.path.join(RES, design_file))
    targets = zd["target_percentiles"].astype(np.float32)
    cell_ids = zd["cell_ids"].astype(str)
    donor_ids = zd["donor_ids"].astype(str)
    if "diagnosis" in zd.files:
        diagnosis = zd["diagnosis"].astype(str)
    else:
        orig = np.load(os.path.join(RES, "discovery_neuron_design.npz"), allow_pickle=True)
        if list(orig["cell_ids"].astype(str)) != list(cell_ids):
            raise RuntimeError("PC discovery design cell order differs from original design")
        diagnosis = orig["diagnosis"].astype(str)
    sublabel = zd["author_sublabel"].astype(str)
    if "n_count" in zd.files:
        n_count = zd["n_count"].astype(float)
        n_feature = zd["n_feature"].astype(float)
    else:
        orig = np.load(os.path.join(RES, "discovery_neuron_design.npz"), allow_pickle=True)
        n_count = orig["n_count"].astype(float)
        n_feature = orig["n_feature"].astype(float)
    Xk = X[:, cols]
    coefB = final["coef_B"].astype(np.float32)
    coefA = final["coef_A"].astype(np.float32)
    intB = float(final["intercept_B"][0])
    intA = float(final["intercept_A"][0])
    scoreB = (Xk @ coefB + intB).astype(np.float32)
    scoreA = (Xk @ coefA[: len(cols)] + targets @ coefA[len(cols) :] + intA).astype(np.float32)
    print("scores", "A", float(scoreA.min()), np.quantile(scoreA, [0.01, 0.5, 0.99]).tolist(), float(scoreA.max()))
    print("scores", "B", float(scoreB.min()), np.quantile(scoreB, [0.01, 0.5, 0.99]).tolist(), float(scoreB.max()))

    donors = sorted(set(donor_ids))
    rows = []
    all_pred = {}
    for mode in ("primary_logit_0", "specificity_95_pooled", "specificity_99_pooled"):
        predA = scoreA >= thresholds["A"][{"primary_logit_0": "calibrated_logit_0", "specificity_95_pooled": "specificity_95_pooled", "specificity_99_pooled": "specificity_99_pooled"}[mode]]
        predB = scoreB >= thresholds["B"][{"primary_logit_0": "calibrated_logit_0", "specificity_95_pooled": "specificity_95_pooled", "specificity_99_pooled": "specificity_99_pooled"}[mode]]
        all_pred[mode] = (predA, predB)
        mode_rows = []
        for d in donors:
            mask = donor_ids == d
            N = int(mask.sum())
            a = int(predA[mask].sum())
            b = int(predB[mask].sum())
            g1 = int(np.sum(predA[mask] & predB[mask]))
            g2 = int(np.sum(predA[mask] & ~predB[mask]))
            g3 = int(np.sum(~predA[mask] & predB[mask]))
            g4 = int(np.sum(~predA[mask] & ~predB[mask]))
            pA = 100.0 * a / N
            pB = 100.0 * b / N
            mode_rows.append(
                {
                    "mode": mode,
                    "donor": d,
                    "diagnosis": diagnosis[mask][0],
                    "N_neurons": N,
                    "A_positive": a,
                    "B_positive": b,
                    "G1_both_DA": g1,
                    "G2_A_only": g2,
                    "G3_B_only": g3,
                    "G4_neither": g4,
                    "pA_pct": pA,
                    "pB_pct": pB,
                    "d_B_minus_A_pp": pB - pA,
                    "total_disagreement_pct": 100.0 * (g2 + g3) / N,
                    "mean_score_A": float(scoreA[mask].mean()),
                    "mean_score_B": float(scoreB[mask].mean()),
                    "d_mean_score_B_minus_A": float(scoreB[mask].mean() - scoreA[mask].mean()),
                    "nCount_median": float(np.median(n_count[mask])),
                    "nFeature_median": float(np.median(n_feature[mask])),
                }
            )
            if mode == "primary_logit_0":
                rows.append(mode_rows[-1])
        # Save mode summaries after loop below.
        if mode == "primary_logit_0":
            primary_rows = mode_rows
        elif mode == "specificity_95_pooled":
            spec95_rows = mode_rows
        else:
            spec99_rows = mode_rows

    df = pd.DataFrame(rows)
    df.to_csv(out_path("discovery_donor_results_primary.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(spec95_rows).to_csv(out_path("discovery_donor_results_spec95.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(spec99_rows).to_csv(out_path("discovery_donor_results_spec99.csv"), index=False, encoding="utf-8-sig")

    summaries = {}
    for mode, mode_rows in [("primary_logit_0", primary_rows), ("specificity_95_pooled", spec95_rows), ("specificity_99_pooled", spec99_rows)]:
        mdf = pd.DataFrame(mode_rows)
        pdv = mdf[mdf.diagnosis == "PD"]
        ctv = mdf[mdf.diagnosis == "CTRL"]
        summaries[mode] = {
            "thresholds": {
                m: thresholds[m][{"primary_logit_0": "calibrated_logit_0", "specificity_95_pooled": "specificity_95_pooled", "specificity_99_pooled": "specificity_99_pooled"}[mode]]
                for m in ("A", "B")
            },
            "pA_contrast_PD_minus_CTRL_pp": welch_stats(pdv.pA_pct, ctv.pA_pct, rng),
            "pB_contrast_PD_minus_CTRL_pp": welch_stats(pdv.pB_pct, ctv.pB_pct, rng),
            "d_change_primary_Delta_pp": welch_stats(pdv.d_B_minus_A_pp, ctv.d_B_minus_A_pp, rng),
            "total_disagreement_contrast_pp": welch_stats(pdv.total_disagreement_pct, ctv.total_disagreement_pct, rng),
            "continuous_score_change_Delta": welch_stats(pdv.d_mean_score_B_minus_A, ctv.d_mean_score_B_minus_A, rng),
            "totals": {
                "N_neurons": int(mdf.N_neurons.sum()),
                "A_positive": int(mdf.A_positive.sum()),
                "B_positive": int(mdf.B_positive.sum()),
                "G1": int(mdf.G1_both_DA.sum()),
                "G2": int(mdf.G2_A_only.sum()),
                "G3": int(mdf.G3_B_only.sum()),
                "G4": int(mdf.G4_neither.sum()),
            },
        }

    # Author subcluster anchor: descriptive only, available for 4,661 / 6,196 nuclei.
    auth = {}
    for label in ["neurons00", "neurons01", "neurons02", "neurons03", "neurons04", "neurons05", ""]:
        auth[label or "unassigned"] = int(np.sum(sublabel == label))
    out = {
        "n_neurons": int(len(cell_ids)),
        "n_donors": len(donors),
        "methods": summaries,
        "author_sublabel_counts": auth,
        "n_A_vs_author_neurons00_cross": {
            "both_DA": int(np.sum((sublabel == "neurons00") & all_pred["primary_logit_0"][0])),
            "author_only": int(np.sum((sublabel == "neurons00") & ~all_pred["primary_logit_0"][0])),
            "model_only": int(np.sum((sublabel != "neurons00") & (sublabel != "") & all_pred["primary_logit_0"][0])),
        },
    }
    with open(out_path("discovery_primary_results.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    print(json.dumps(out["methods"]["primary_logit_0"], ensure_ascii=False, indent=2))
    print("author anchor", out["n_A_vs_author_neurons00_cross"])


if __name__ == "__main__":
    main()
