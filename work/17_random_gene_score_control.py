#!/usr/bin/env python3
"""Optional M-E3: direct linear-score removal of target vs matched random
background genes from the frozen final A model (no retraining)."""
import json, os
import numpy as np
from scipy import sparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "work", "results")
N_DRAWS = 1000
SEED = 20261221


def contrast_from_pred(pred, baseline, donor, diag):
    d = 100.0 * (pred.astype(np.float64) - baseline.astype(np.float64))
    dv = []
    for g in ("PD", "CTRL"):
        vals = []
        for don in sorted(set(donor[diag == g])):
            mask = (diag == g) & (donor == don)
            vals.append(d.mean() if mask.any() and False else d[mask].mean())
        dv.append(np.mean(vals))
    return float(dv[0] - dv[1])


def main():
    rng = np.random.default_rng(SEED)
    z = np.load(os.path.join(RES, "pc_discovery_design.npz"), allow_pickle=True)
    X = sparse.csr_matrix((z["X_data"], z["X_indices"], z["X_indptr"]), shape=tuple(int(x) for x in z["X_shape"]))
    targets = z["target_percentiles"].astype(np.float32)
    orig = np.load(os.path.join(RES, "discovery_neuron_design.npz"), allow_pickle=True)
    donor = orig["donor_ids"].astype(str); diag = orig["diagnosis"].astype(str)
    m = np.load(os.path.join(ROOT, "work", "models", "pc_a1e-4_conv", "final_models.npz"))
    cols = m["cols"].astype(np.int32); coef = m["coef_A"].astype(np.float32)
    bgcoef = coef[:len(cols)]; tcoef = coef[len(cols):]
    Xk = X[:, cols]
    score_full = np.asarray(Xk @ bgcoef + targets @ tcoef + float(m["intercept_A"][0])).ravel()
    pred_full = score_full >= 0

    # Directly subtract target contribution while keeping all background coefficients fixed.
    target_contrib = np.asarray(targets @ tcoef).ravel()
    score_minus_targets_direct = score_full - target_contrib
    pred_direct = score_minus_targets_direct >= 0
    direct = {
        "flips": int(np.sum(pred_full != pred_direct)),
        "G2_full_only": int(np.sum(pred_full & ~pred_direct)),
        "G3_direct_only": int(np.sum(~pred_full & pred_direct)),
        "Delta_direct_removal_minus_full_pp": contrast_from_pred(pred_direct, pred_full, donor, diag),
    }

    # Match each target to selected background genes by mean control detection
    # fraction; then sample one matched background gene for each target.
    stats = np.load(os.path.join(RES, "reference_gene_stats.npz"), allow_pickle=True)
    rawgenes = stats["genes"].astype(str)
    target_names = ["TH", "SLC6A3", "DDC", "SLC18A2"]
    target_raw = np.array([int(np.where(rawgenes == g)[0][0]) for g in target_names])
    def detect_rate(idx):
        da = stats["detect_da"][:, idx] / stats["n_da"][:, None]
        nd = stats["detect_nd"][:, idx] / stats["n_nd"][:, None]
        return (da + nd).mean(axis=0) / 2.0
    target_rate = detect_rate(target_raw)
    rawidx = np.load(os.path.join(RES, "pc_pool_reference_rawidx.npy")).astype(np.int64)[cols]
    bg_rate = detect_rate(rawidx)
    candidates = []
    for tr in target_rate:
        # Keep genes with nonzero coefficient and within roughly +/-35% relative detection.
        ok = (bgcoef != 0) & (bg_rate >= tr / 1.35) & (bg_rate <= tr * 1.35)
        if ok.sum() < 20:
            ok = (bgcoef != 0) & (np.abs(np.log((bg_rate + 1e-6) / (tr + 1e-6))) <= 0.7)
        candidates.append(np.flatnonzero(ok))
    print("target rates", target_rate.tolist(), "candidate counts", [len(x) for x in candidates], flush=True)

    draw_flips = np.empty(N_DRAWS, np.int32)
    draw_delta = np.empty(N_DRAWS, np.float64)
    for k in range(N_DRAWS):
        chosen = [int(rng.choice(c)) for c in candidates]
        contrib = np.zeros(len(score_full), dtype=np.float32)
        for j in chosen:
            contrib += np.asarray(Xk[:, j].toarray()).ravel() * bgcoef[j]
        pred_pert = (score_full - contrib) >= 0
        draw_flips[k] = int(np.sum(pred_pert != pred_full))
        draw_delta[k] = contrast_from_pred(pred_pert, pred_full, donor, diag)
        if (k + 1) % 200 == 0:
            print("draws", k + 1, flush=True)
    out = {
        "note": "Linear-score direct removal without retraining; exploratory M-E3 control, not the retrained A-vs-B primary estimand.",
        "target_names": target_names,
        "target_mean_control_detection": dict(zip(target_names, target_rate.astype(float).tolist())),
        "matched_candidate_counts": [int(len(c)) for c in candidates],
        "direct_target_removal": direct,
        "random_matched_four_gene": {
            "n_draws": N_DRAWS,
            "flips_min_median_max": [int(draw_flips.min()), float(np.median(draw_flips)), int(draw_flips.max())],
            "abs_Delta_median_max_pp": [float(np.median(np.abs(draw_delta))), float(np.max(np.abs(draw_delta)))],
            "Delta_q025_q50_q975_pp": [float(x) for x in np.quantile(draw_delta, [0.025, 0.5, 0.975])],
            "direct_target_abs_Delta_percentile": float(np.mean(np.abs(draw_delta) <= abs(direct["Delta_direct_removal_minus_full_pp"])) * 100),
            "direct_target_flips_percentile": float(np.mean(draw_flips <= direct["flips"]) * 100),
        },
    }
    with open(os.path.join(RES, "random_gene_score_control.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
