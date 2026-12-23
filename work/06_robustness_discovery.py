#!/usr/bin/env python3
"""Core sensitivity analyses after the primary discovery result."""
import json
import os
import numpy as np
import pandas as pd
from scipy import sparse, stats
from sklearn.metrics import f1_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "work", "results")
MODEL_TAG = os.environ.get("MODEL_TAG", "coverage_a1e-5")
OUT_PREFIX = os.environ.get("OUT_PREFIX", "")
DESIGN_MODE = os.environ.get("DESIGN_MODE", "all")
MODEL_DIR = os.path.join(ROOT, "work", "models", MODEL_TAG)


def out_path(name):
    return os.path.join(RES, OUT_PREFIX + name)


def delta_ci(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    diff = a.mean() - b.mean()
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    t, p = stats.ttest_ind(a, b, equal_var=False)
    tc = stats.t.ppf(0.975, df)
    return {
        "PD_mean": float(a.mean()),
        "CTRL_mean": float(b.mean()),
        "Delta": float(diff),
        "SE": float(se),
        "df": float(df),
        "t": float(t),
        "p": float(p),
        "CI95": [float(diff - tc * se), float(diff + tc * se)],
    }


def main():
    design_file = "pc_discovery_design.npz" if DESIGN_MODE == "pc" else "discovery_neuron_design.npz"
    z = np.load(os.path.join(RES, design_file), allow_pickle=True)
    X = sparse.csr_matrix((z["X_data"], z["X_indices"], z["X_indptr"]), shape=tuple(int(x) for x in z["X_shape"]))
    targets = z["target_percentiles"].astype(np.float32)
    donor_ids = z["donor_ids"].astype(str)
    orig = np.load(os.path.join(RES, "discovery_neuron_design.npz"), allow_pickle=True)
    if "diagnosis" in z.files:
        diagnosis = z["diagnosis"].astype(str)
    else:
        diagnosis = orig["diagnosis"].astype(str)
    sublabel = z["author_sublabel"].astype(str)
    if "n_count" in z.files:
        n_count = z["n_count"].astype(float)
        n_feature = z["n_feature"].astype(float)
    else:
        n_count = orig["n_count"].astype(float)
        n_feature = orig["n_feature"].astype(float)
    m = np.load(os.path.join(MODEL_DIR, "final_models.npz"))
    cols = m["cols"].astype(np.int32)
    Xk = X[:, cols]
    scoreB = (Xk @ m["coef_B"].astype(np.float32) + float(m["intercept_B"][0])).astype(np.float32)
    scoreA = (
        Xk @ m["coef_A"][: len(cols)].astype(np.float32)
        + targets @ m["coef_A"][len(cols) :].astype(np.float32)
        + float(m["intercept_A"][0])
    ).astype(np.float32)
    predA, predB = scoreA >= 0, scoreB >= 0

    donors = sorted(set(donor_ids))
    base = []
    for d in donors:
        mask = donor_ids == d
        N = int(mask.sum())
        pa = 100 * predA[mask].mean()
        pb = 100 * predB[mask].mean()
        base.append(
            {
                "donor": d,
                "diagnosis": diagnosis[mask][0],
                "N": N,
                "pA": pa,
                "pB": pb,
                "d": pb - pa,
                "G2": int(np.sum(predA[mask] & ~predB[mask])),
                "G3": int(np.sum(~predA[mask] & predB[mask])),
            }
        )
    df = pd.DataFrame(base)
    pdv, ctv = df[df.diagnosis == "PD"], df[df.diagnosis == "CTRL"]
    out = {"primary": delta_ci(pdv.d, ctv.d)}

    loo = {}
    for d in donors:
        sub = df[df.donor != d]
        loo[d] = float(sub[sub.diagnosis == "PD"].d.mean() - sub[sub.diagnosis == "CTRL"].d.mean())
    out["leave_one_donor_out_Delta"] = loo
    vals = np.array(list(loo.values()))
    out["leave_one_donor_out_summary"] = {
        "min": float(vals.min()),
        "max": float(vals.max()),
        "donor_at_min": max(loo, key=lambda k: -loo[k]),
        "donor_at_max": max(loo, key=loo.get),
        "all_abs_below_1pp": bool(np.max(np.abs(vals)) < 1.0),
    }
    out["donor_change_distribution"] = {
        group: {
            "positive": int((g.d > 0).sum()),
            "zero": int((g.d == 0).sum()),
            "negative": int((g.d < 0).sum()),
        }
        for group, g in [("PD", pdv), ("CTRL", ctv)]
    }
    sub = df[df.donor != "s.0147"]
    out["exclude_s0147"] = {
        "PD_mean_d": float(sub[sub.diagnosis == "PD"].d.mean()),
        "CTRL_mean_d": float(sub[sub.diagnosis == "CTRL"].d.mean()),
        "Delta": float(sub[sub.diagnosis == "PD"].d.mean() - sub[sub.diagnosis == "CTRL"].d.mean()),
        "note": "Descriptive Delta recomputed without participant s.0147; primary Welch CI is in primary.",
    }
    sub50 = df[df.N >= 50]
    out["N_ge_50_only"] = delta_ci(sub50[sub50.diagnosis == "PD"].d, sub50[sub50.diagnosis == "CTRL"].d)
    out["N_ge_50_donor_counts"] = {
        "PD": int((sub50.diagnosis == "PD").sum()),
        "CTRL": int((sub50.diagnosis == "CTRL").sum()),
    }

    # Probability-threshold curve; score is treated as a monotone decision score.
    rows = []
    for prob in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        thr = float(np.log(prob / (1 - prob)))
        papred = scoreA >= thr
        pbpred = scoreB >= thr
        dd = []
        pa_list = {}
        for group in ("PD", "CTRL"):
            gd = []
            for d in donors:
                mask = donor_ids == d
                if diagnosis[mask][0] != group:
                    continue
                pa = 100 * papred[mask].mean()
                pb = 100 * pbpred[mask].mean()
                pa_list.setdefault(group, []).append(pa)
                gd.append(pb - pa)
            pa_list[group + "_mean_d"] = float(np.mean(gd))
        pa_contrast = float(np.mean(pa_list["PD"]) - np.mean(pa_list["CTRL"]))
        delta = float(pa_list["PD_mean_d"] - pa_list["CTRL_mean_d"])
        rows.append({"probability_threshold": prob, "score_threshold_logit": thr, "A_contrast_pp": pa_contrast, "Delta_pp": delta})
    pd.DataFrame(rows).to_csv(out_path("discovery_threshold_curve.csv"), index=False)
    out["threshold_curve"] = rows

    # QC / quality risk by A/B agreement group.
    groups = {
        "G1_both_DA": predA & predB,
        "G2_A_only": predA & ~predB,
        "G3_B_only": ~predA & predB,
        "G4_neither": ~predA & ~predB,
    }
    qrows = []
    for name, mask in groups.items():
        qrows.append(
            {
                "group": name,
                "n": int(mask.sum()),
                "donors_with_group": int(len(set(donor_ids[mask]))),
                "nCount_median": float(np.median(n_count[mask])) if mask.any() else None,
                "nFeature_median": float(np.median(n_feature[mask])) if mask.any() else None,
                "nCount_IQR": [float(x) for x in np.quantile(n_count[mask], [0.25, 0.75])] if mask.any() else None,
                "nFeature_IQR": [float(x) for x in np.quantile(n_feature[mask], [0.25, 0.75])] if mask.any() else None,
            }
        )
    pd.DataFrame(qrows).to_csv(out_path("discovery_group_quality.csv"), index=False)
    out["group_quality"] = qrows

    # Cross-check against author subcluster label where available.
    known = sublabel != ""
    author_da = sublabel == "neurons00"
    ctab = {}
    marker_resolved = np.isin(sublabel, ["neurons00", "neurons01", "neurons02", "neurons03", "neurons04", "neurons05"])
    da_like = np.isin(sublabel, ["neurons00", "neurons01"])
    resolved_non_da = marker_resolved & (~da_like)
    for method, pred in [("A", predA), ("B", predB)]:
        ctab[method] = {
            "known_labeled_n": int(known.sum()),
            "both_model_and_author_DA": int((known & author_da & pred).sum()),
            "author_DA_model_nonDA": int((known & author_da & ~pred).sum()),
            "author_nonDA_model_DA": int((known & ~author_da & pred).sum()),
            "both_nonDA": int((known & ~author_da & ~pred).sum()),
            "sensitivity_vs_author_neurons00": float((known & author_da & pred).sum() / (known & author_da).sum()),
            "specificity_vs_author_non_neurons00": float((known & ~author_da & ~pred).sum() / (known & ~author_da).sum()),
            "marker_resolved_anchor": {
                "definition": "DA-like=neurons00 or neurons01; resolved non-DA=neurons02-05; unassigned excluded",
                "n_DA_like": int(da_like.sum()),
                "n_resolved_non_DA": int(resolved_non_da.sum()),
                "sensitivity_DA_like": float(pred[da_like].mean()),
                "specificity_resolved_non_DA": float((~pred[resolved_non_da]).mean()),
                "macro_F1_resolved": float(
                    f1_score(da_like[marker_resolved].astype(int), pred[marker_resolved].astype(int), average="macro")
                ),
                "unassigned_model_DA_call_rate": float(pred[sublabel == ""].mean()),
            },
        }
    out["author_sublabel_crosscheck"] = ctab
    out["score_correlation_A_B"] = float(np.corrcoef(scoreA, scoreB)[0, 1])
    out["coef_correlation_background_A_B"] = float(np.corrcoef(m["coef_A"][: len(cols)], m["coef_B"])[0, 1])
    with open(out_path("discovery_robustness.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
