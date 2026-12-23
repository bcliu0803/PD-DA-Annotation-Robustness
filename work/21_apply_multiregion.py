#!/usr/bin/env python3
"""Frozen final-model validation in the independent multi-region substantia
nigra neuronal subset."""
import json, os
import numpy as np, pandas as pd
from scipy import sparse, stats
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "work", "results")
MODEL = os.path.join(ROOT, "work", "models", "pc_a1e-4_conv", "final_models.npz")
RNG_SEED = 20261222


def contrast(a, b, rng, n_boot=5000, n_perm=20000):
    a, b = np.asarray(a, float), np.asarray(b, float)
    diff = float(a.mean() - b.mean()); va, vb = a.var(ddof=1)/len(a), b.var(ddof=1)/len(b); se = float(np.sqrt(va+vb))
    df = (va+vb)**2 / (va**2/(len(a)-1) + vb**2/(len(b)-1)); t, p = stats.ttest_ind(a, b, equal_var=False); tc = stats.t.ppf(.975, df)
    boot = np.empty(n_boot)
    for k in range(n_boot): boot[k] = rng.choice(a, len(a), replace=True).mean() - rng.choice(b, len(b), replace=True).mean()
    pooled = np.concatenate([a, b]); perm = np.empty(n_perm)
    for k in range(n_perm):
        rng.shuffle(pooled); perm[k] = pooled[:len(a)].mean() - pooled[len(a):].mean()
    return {"PD_mean": float(a.mean()), "normal_mean": float(b.mean()), "difference_PD_minus_normal": diff, "SE": se, "df": float(df), "t": float(t),
            "p_two_sided": float(p), "CI95_t": [float(diff-tc*se), float(diff+tc*se)], "bootstrap_CI95_percentile": [float(x) for x in np.quantile(boot,[.025,.975])],
            "permutation_p_two_sided": float((1+np.sum(np.abs(perm)>=abs(diff)))/(n_perm+1)), "n_PD": len(a), "n_normal": len(b)}


def main():
    rng = np.random.default_rng(RNG_SEED)
    z = np.load(os.path.join(RES, "pc_multiregion_design.npz"), allow_pickle=True)
    X = sparse.csr_matrix((z["X_data"], z["X_indices"], z["X_indptr"]), shape=tuple(int(x) for x in z["X_shape"]))
    t = z["target_percentiles"].astype(np.float32); disease = z["disease"].astype(str); donor = z["donor_id"].astype(str); author = z["author_cell_type"].astype(str); sex = z["sex"].astype(str); age = z["age"].astype(str)
    m = np.load(MODEL); cols = m["cols"].astype(np.int32); Xk = X[:, cols]
    sa = (Xk @ m["coef_A"][:len(cols)] + t @ m["coef_A"][len(cols):] + float(m["intercept_A"][0])).astype(np.float32)
    sb = (Xk @ m["coef_B"] + float(m["intercept_B"][0])).astype(np.float32); pa, pb = sa >= 0, sb >= 0
    y = (author == "Dopaminergic").astype(np.int8)
    rows = []
    for d in sorted(set(donor)):
        mask = donor == d; n = int(mask.sum()); a = int(pa[mask].sum()); b = int(pb[mask].sum())
        g1 = int(np.sum(pa[mask] & pb[mask])); g2 = int(np.sum(pa[mask] & ~pb[mask])); g3 = int(np.sum(~pa[mask] & pb[mask])); g4 = int(np.sum(~pa[mask] & ~pb[mask]))
        rows.append({"donor": d, "disease": disease[mask][0], "sex": sex[mask][0], "age": age[mask][0], "n_neurons": n,
                     "author_Dopaminergic": int(y[mask].sum()), "author_Dopaminergic_pct": 100*float(y[mask].mean()),
                     "A_positive": a, "B_positive": b, "pA_pct": 100*a/n, "pB_pct": 100*b/n, "d_pct": 100*(b-a)/n,
                     "G1": g1, "G2": g2, "G3": g3, "G4": g4, "total_disagreement_pct": 100*(g2+g3)/n,
                     "A_score_median": float(np.median(sa[mask])), "B_score_median": float(np.median(sb[mask]))})
    df = pd.DataFrame(rows); df.to_csv(os.path.join(RES, "multiregion_donor_results_primary.csv"), index=False, encoding="utf-8-sig")
    pdv = df[df.disease == "Parkinson disease"]; nv = df[df.disease == "normal"]
    out = {"n_neurons": int(len(donor)), "n_PD_donors": int(len(pdv)), "n_normal_donors": int(len(nv)),
           "classifier_positive": {"A": int(pa.sum()), "B": int(pb.sum()), "G1": int(np.sum(pa&pb)), "G2": int(np.sum(pa&~pb)), "G3": int(np.sum(~pa&pb)), "G4": int(np.sum(~pa&~pb))},
           "author_label_crosscheck": {}, "PD_vs_normal": {}}
    for name, score, pred in [("A", sa, pa), ("B", sb, pb)]:
        out["author_label_crosscheck"][name] = {
            "AUROC": float(roc_auc_score(y, score)), "AUPRC": float(average_precision_score(y, score)),
            "Dopaminergic_sensitivity": float(pred[y==1].mean()), "GABA_SN_specificity": float((~pred[y==0]).mean()),
            "Dopaminergic_positive_n": int(pred[y==1].sum()), "Dopaminergic_n": int((y==1).sum()), "GABA_SN_positive_n": int(pred[y==0].sum()), "GABA_SN_n": int((y==0).sum()),
        }
    out["PD_vs_normal"]["pA_contrast_pp"] = contrast(pdv.pA_pct, nv.pA_pct, rng)
    out["PD_vs_normal"]["pB_contrast_pp"] = contrast(pdv.pB_pct, nv.pB_pct, rng)
    out["PD_vs_normal"]["Delta_pp"] = contrast(pdv.d_pct, nv.d_pct, rng)
    out["PD_vs_normal"]["author_Dopaminergic_contrast_pp"] = contrast(pdv.author_Dopaminergic_pct, nv.author_Dopaminergic_pct, rng)
    out["PD_vs_normal"]["total_disagreement_contrast_pp"] = contrast(pdv.total_disagreement_pct, nv.total_disagreement_pct, rng)
    with open(os.path.join(RES, "multiregion_results.json"), "w", encoding="utf-8") as fh: json.dump(out, fh, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
