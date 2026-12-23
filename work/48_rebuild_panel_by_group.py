#!/usr/bin/env python3
"""Recreate discovery marker-panel summaries by A/B transition group."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp


ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "work/results"
MODEL = ROOT / "work/models/pc_a1e-4_conv/final_models.npz"
RESERVED = ["PITX3", "FOXA2", "EN1", "LMX1B", "KCNJ6"]
NEURAL = ["SNAP25", "SYT1", "RBFOX3"]
GLIAL = ["AQP4", "SLC1A3", "CD74", "MOBP", "MBP", "PLP1"]
DAEXTRA = ["NR4A2", "AGTR1"]


def main():
    z = np.load(RES / "pc_discovery_design.npz", allow_pickle=True)
    x = sp.csr_matrix((z["X_data"], z["X_indices"], z["X_indptr"]),
                      shape=tuple(int(v) for v in z["X_shape"]))
    targets = z["target_percentiles"].astype(np.float32)
    m = np.load(MODEL)
    cols = m["cols"].astype(np.int32)
    sa = x[:, cols] @ m["coef_A"][:len(cols)] + targets @ m["coef_A"][len(cols):] + float(m["intercept_A"][0])
    sb = x[:, cols] @ m["coef_B"] + float(m["intercept_B"][0])
    a, b = np.asarray(sa) >= 0, np.asarray(sb) >= 0
    panel = np.load(RES / "discovery_panel_counts.npz", allow_pickle=True)
    counts = panel["counts"]
    genes = panel["genes"].astype(str).tolist()
    gi = {g: i for i, g in enumerate(genes)}
    orig = np.load(RES / "discovery_neuron_design.npz", allow_pickle=True)
    donors = orig["donor_ids"].astype(str)
    n_count, n_feature = orig["n_count"], orig["n_feature"]
    groups = {
        "G1_both_DA": a & b, "G2_A_only": a & ~b,
        "G3_B_only": ~a & b, "G4_neither": ~a & ~b,
    }
    out = {"groups": []}
    for name, mask in groups.items():
        row = {
            "group": name, "n": int(mask.sum()), "donors": int(len(set(donors[mask]))),
            "nCount_median": float(np.median(n_count[mask])),
            "nFeature_median": float(np.median(n_feature[mask])),
        }
        for gene in genes:
            row[f"{gene}_detect_pct"] = float(100 * (counts[mask, gi[gene]] > 0).mean())
        for prefix, marker_set in [("reserved", RESERVED), ("neural", NEURAL),
                                   ("glial", GLIAL), ("daextra", DAEXTRA)]:
            detected = np.sum(counts[mask][:, [gi[g] for g in marker_set]] > 0, axis=1)
            row[f"{prefix}_score_mean"] = float(detected.mean())
            row[f"{prefix}_any_detect_pct"] = float(100 * (detected > 0).mean())
        out["groups"].append(row)
    out.update(reserved=RESERVED, neural=NEURAL, glial=GLIAL, daextra=DAEXTRA)
    (RES / "discovery_panel_by_group.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("WROTE discovery_panel_by_group.json")


if __name__ == "__main__":
    main()
