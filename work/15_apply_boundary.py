#!/usr/bin/env python3
"""Frozen protein-coding model applied to GSE157783 neuronal boundary states."""
import json, os
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "work", "results")
MODEL = os.path.join(ROOT, "work", "models", "pc_a1e-4_conv", "final_models.npz")


def main():
    z = np.load(os.path.join(RES, "pc_boundary_design.npz"), allow_pickle=True)
    X = sparse.csr_matrix((z["X_data"], z["X_indices"], z["X_indptr"]), shape=tuple(int(x) for x in z["X_shape"]))
    t = z["target_percentiles"].astype(np.float32); tc = z["target_counts"].astype(np.float32)
    ont = z["ontology"].astype(str); patient = z["patient"].astype(str)
    m = np.load(MODEL); cols = m["cols"].astype(np.int32); Xk = X[:, cols]
    sa = (Xk @ m["coef_A"][:len(cols)] + t @ m["coef_A"][len(cols):] + float(m["intercept_A"][0])).astype(np.float32)
    sb = (Xk @ m["coef_B"] + float(m["intercept_B"][0])).astype(np.float32)
    pa, pb = sa >= 0, sb >= 0
    rows = []
    for typ in sorted(set(ont)):
        mask = ont == typ
        rows.append({"ontology": typ, "n": int(mask.sum()), "A_positive": int(pa[mask].sum()), "B_positive": int(pb[mask].sum()),
                     "A_positive_pct": 100*float(pa[mask].mean()), "B_positive_pct": 100*float(pb[mask].mean()),
                     "A_score_median": float(np.median(sa[mask])), "B_score_median": float(np.median(sb[mask])),
                     "G1": int(np.sum(pa[mask] & pb[mask])), "G2": int(np.sum(pa[mask] & ~pb[mask])),
                     "G3": int(np.sum(~pa[mask] & pb[mask])), "G4": int(np.sum(~pa[mask] & ~pb[mask]))})
    df = pd.DataFrame(rows); df.to_csv(os.path.join(RES, "boundary_ontology_results.csv"), index=False, encoding="utf-8-sig")
    names = ["TH", "SLC6A3", "DDC", "SLC18A2"]; marker_rows = []
    for typ in sorted(set(ont)):
        mask = ont == typ; rec = {"ontology": typ, "n": int(mask.sum())}
        for j, g in enumerate(names):
            rec[g+"_detect_pct"] = 100*float((tc[mask, j] > 0).mean()); rec[g+"_mean_positive_pct"] = float(t[mask, j].mean())
        marker_rows.append(rec)
    pd.DataFrame(marker_rows).to_csv(os.path.join(RES, "boundary_marker_by_ontology.csv"), index=False, encoding="utf-8-sig")
    da = ont == "DaNs"; cad = ont == "CADPS2+ neurons"
    resolved_non_da = np.isin(ont, ["GABA", "Excitatory", "Inhibitory"])
    out = {
        "n_neurons": int(len(ont)),
        "classifier_positive": {"A": int(pa.sum()), "B": int(pb.sum()), "G1": int(np.sum(pa & pb)), "G2": int(np.sum(pa & ~pb)), "G3": int(np.sum(~pa & pb)), "G4": int(np.sum(~pa & ~pb))},
        "by_ontology": rows,
        "DaN_vs_resolved_nonDA": {},
        "CADPS2_high_lowTH": {},
        "patient_by_ontology": {p: {typ: int(np.sum((patient == p) & (ont == typ))) for typ in sorted(set(ont))} for p in sorted(set(patient))},
    }
    y = da[da | resolved_non_da].astype(int); idx = da | resolved_non_da
    for name, score, pred in [("A", sa, pa), ("B", sb, pb)]:
        out["DaN_vs_resolved_nonDA"][name] = {
            "AUROC": float(roc_auc_score(y, score[idx])), "AUPRC": float(average_precision_score(y, score[idx])),
            "DaN_sensitivity": float(pred[da].mean()), "resolved_nonDA_specificity": float((~pred[resolved_non_da]).mean()),
            "DaN_positive_n": int(pred[da].sum()), "DaN_n": int(da.sum()), "resolved_nonDA_n": int(resolved_non_da.sum()),
        }
        out["CADPS2_high_lowTH"][name] = {"n": int(cad.sum()), "positive": int(pred[cad].sum()), "positive_pct": 100*float(pred[cad].mean()),
                                          "score_median": float(np.median((sa if name=="A" else sb)[cad])),
                                          "score_mean": float(np.mean((sa if name=="A" else sb)[cad]))}
    with open(os.path.join(RES, "boundary_results.json"), "w", encoding="utf-8") as fh: json.dump(out, fh, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
