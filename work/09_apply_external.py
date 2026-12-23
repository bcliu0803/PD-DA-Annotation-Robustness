#!/usr/bin/env python3
"""Frozen-model external validation in GSE329625 neuronal nuclei."""
import json
import os
import numpy as np
import pandas as pd
from scipy import sparse, stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "work", "results")
MODEL_TAG = os.environ.get("MODEL_TAG", "coverage_a1e-5")
OUT_PREFIX = os.environ.get("OUT_PREFIX", "")
DESIGN_MODE = os.environ.get("DESIGN_MODE", "all")
MODEL_DIR = os.path.join(ROOT, "work", "models", MODEL_TAG)
RNG_SEED = 20261221


def outp(name):
    return os.path.join(RES, OUT_PREFIX + name)


def contrast(a, b, rng, n_boot=5000, n_perm=20000):
    a, b = np.asarray(a, float), np.asarray(b, float)
    diff = float(a.mean() - b.mean())
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = float(np.sqrt(va + vb))
    df = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    t, p = stats.ttest_ind(a, b, equal_var=False)
    tc = stats.t.ppf(0.975, df)
    boot = np.empty(n_boot)
    for k in range(n_boot):
        boot[k] = rng.choice(a, len(a), replace=True).mean() - rng.choice(b, len(b), replace=True).mean()
    pooled = np.concatenate([a, b])
    perm = np.empty(n_perm)
    for k in range(n_perm):
        rng.shuffle(pooled)
        perm[k] = pooled[: len(a)].mean() - pooled[len(a) :].mean()
    return {
        "PD_mean": float(a.mean()), "CTRL_mean": float(b.mean()), "difference_PD_minus_CTRL": diff,
        "SE": se, "df": float(df), "t": float(t), "p_two_sided": float(p),
        "CI95_t": [float(diff - tc * se), float(diff + tc * se)],
        "bootstrap_CI95_percentile": [float(x) for x in np.quantile(boot, [0.025, 0.975])],
        "permutation_p_two_sided": float((1 + np.sum(np.abs(perm) >= abs(diff))) / (n_perm + 1)),
        "n_PD": len(a), "n_CTRL": len(b),
    }


def main():
    rng = np.random.default_rng(RNG_SEED)
    design_file = "pc_external_design.npz" if DESIGN_MODE == "pc" else "external_neuron_design.npz"
    d = np.load(os.path.join(RES, design_file), allow_pickle=True)
    X = sparse.csr_matrix((d["X_data"], d["X_indices"], d["X_indptr"]), shape=tuple(int(x) for x in d["X_shape"]))
    targets = d["target_percentiles"].astype(np.float32)
    sample = d["sample_ids"].astype(str)
    disease = d["disease"].astype(str)
    cell_type = d["cell_type"].astype(str)
    cell_subtype = d["cell_subtype"].astype(str)
    sex = d["sex"].astype(str)
    replicate = d["replicate"].astype(str)
    m = np.load(os.path.join(MODEL_DIR, "final_models.npz"))
    cols = m["cols"].astype(np.int32)
    Xk = X[:, cols]
    scoreB = (Xk @ m["coef_B"].astype(np.float32) + float(m["intercept_B"][0])).astype(np.float32)
    scoreA = (
        Xk @ m["coef_A"][: len(cols)].astype(np.float32)
        + targets @ m["coef_A"][len(cols) :].astype(np.float32)
        + float(m["intercept_A"][0])
    ).astype(np.float32)
    print("scores A", np.quantile(scoreA, [0, .01, .5, .99, 1]).tolist(), flush=True)
    print("scores B", np.quantile(scoreB, [0, .01, .5, .99, 1]).tolist(), flush=True)

    donors = sorted(set(sample))
    predA, predB = scoreA >= 0, scoreB >= 0
    rows = []
    for s in donors:
        mask = sample == s
        N = int(mask.sum())
        a, b = int(predA[mask].sum()), int(predB[mask].sum())
        g1 = int(np.sum(predA[mask] & predB[mask]))
        g2 = int(np.sum(predA[mask] & ~predB[mask]))
        g3 = int(np.sum(~predA[mask] & predB[mask]))
        g4 = int(np.sum(~predA[mask] & ~predB[mask]))
        rows.append({
            "sample": s, "disease_group": disease[mask][0], "sex": sex[mask][0],
            "N_neurons": N, "author_DaN": int(np.sum(cell_type[mask] == "DaN")),
            "A_positive": a, "B_positive": b, "G1": g1, "G2": g2, "G3": g3, "G4": g4,
            "pA_pct": 100 * a / N, "pB_pct": 100 * b / N, "d_pct": 100 * (b - a) / N,
            "author_DaN_pct": 100 * np.mean(cell_type[mask] == "DaN"),
            "total_disagreement_pct": 100 * (g2 + g3) / N,
            "nCount_median_meta": float(np.median(d["metadata_nCount"][mask])),
            "nFeature_median_meta": float(np.median(d["metadata_nFeature"][mask])),
        })
    df = pd.DataFrame(rows)
    df.to_csv(outp("external_donor_results_primary.csv"), index=False, encoding="utf-8-sig")
    pdv = df[df.disease_group.str.startswith("PD_")]
    ctv = df[df.disease_group == "CTR"]
    ilbd = df[df.disease_group.str.startswith("ILBD_")]
    out = {
        "model_tag": MODEL_TAG,
        "n_nuclei": int(len(sample)), "n_samples": len(donors),
        "disease_counts": df.disease_group.value_counts().to_dict(),
        "classifier_positive_totals": {
            "A_positive": int(predA.sum()), "B_positive": int(predB.sum()),
            "G1": int(df.G1.sum()), "G2": int(df.G2.sum()), "G3": int(df.G3.sum()), "G4": int(df.G4.sum()),
        },
        "author_label_crosscheck_all_groups": {},
        "PD_vs_CTRL": {
            "pA_contrast_pp": contrast(pdv.pA_pct, ctv.pA_pct, rng),
            "pB_contrast_pp": contrast(pdv.pB_pct, ctv.pB_pct, rng),
            "Delta_pp": contrast(pdv.d_pct, ctv.d_pct, rng),
            "author_DaN_contrast_pp": contrast(pdv.author_DaN_pct, ctv.author_DaN_pct, rng),
            "total_disagreement_contrast_pp": contrast(pdv.total_disagreement_pct, ctv.total_disagreement_pct, rng),
        },
        "stage_descriptive": {
            group: {
                "n_samples": int(len(g)), "pA_mean": float(g.pA_pct.mean()), "pB_mean": float(g.pB_pct.mean()),
                "d_mean": float(g.d_pct.mean()), "author_DaN_mean": float(g.author_DaN_pct.mean()),
            }
            for group, g in [("CTR", ctv), ("PD_B3-4", df[df.disease_group == "PD_B3-4"]),
                             ("PD_B5-6", df[df.disease_group == "PD_B5-6"]),
                             ("ILBD_B1-2", df[df.disease_group == "ILBD_B1-2"]),
                             ("ILBD_B3-4", df[df.disease_group == "ILBD_B3-4"])]
        },
        "ILBD_only": {
            "pA_mean": float(ilbd.pA_pct.mean()), "pB_mean": float(ilbd.pB_pct.mean()),
            "d_mean": float(ilbd.d_pct.mean()), "author_DaN_mean": float(ilbd.author_DaN_pct.mean()),
        },
    }
    for method, pred in [("A", predA), ("B", predB)]:
        author = cell_type == "DaN"
        out["author_label_crosscheck_all_groups"][method] = {
            "sensitivity_vs_author_DaN": float(pred[author].mean()),
            "specificity_vs_author_GABA": float((~pred[~author]).mean()),
            "author_DaN_model_nonDA": int(np.sum(author & ~pred)),
            "author_GABA_model_DA": int(np.sum(~author & pred)),
            "macro_F1": float(__import__("sklearn.metrics", fromlist=["f1_score"]).f1_score(author.astype(int), pred.astype(int), average="macro")),
        }
    with open(outp("external_results.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
