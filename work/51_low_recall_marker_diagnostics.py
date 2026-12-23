#!/usr/bin/env python3
"""Trace low recall in the independent atlas back to raw-count strata."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp


ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "work/results"
OUT = RES / "low_recall_diagnostics"
SUBSET = ROOT / "work/data/multiregion_pd_subset/multiregion_PD_SN_neurons_raw.h5ad"
OBS = ROOT / "work/data/multiregion_pd_subset/multiregion_PD_SN_neurons_obs.csv"
MODEL = ROOT / "work/models/pc_a1e-4_conv/final_models.npz"
MARKERS = ["TH", "SLC6A3", "DDC", "SLC18A2"]


def decode(value):
    return value.decode("utf-8", "replace") if isinstance(value, bytes) else str(value)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    obs = pd.read_csv(OBS)
    names = obs["bpcells_name"].astype(str).to_numpy()
    author = obs["author_cell_type"].astype(str).to_numpy()
    disease = obs["disease"].astype(str).to_numpy()

    with h5py.File(SUBSET, "r") as h:
        x = h["X"]
        matrix = sp.csr_matrix(
            (
                np.asarray(x["data"][:], dtype=np.float32),
                np.asarray(x["indices"][:], dtype=np.int32),
                np.asarray(x["indptr"][:], dtype=np.int64),
            ),
            shape=(len(names), int(h["var"]["_index"]["values"].shape[0])),
        )
        group = h["var"]["feature_name"]
        cats = np.array([decode(v) for v in group["categories"][:]], dtype=object)
        codes = group["codes"][:]
        genes = np.where(codes >= 0, cats[np.maximum(codes, 0)], "").astype(str)

    # Model calls are recomputed on the canonical row order and checked against obs.
    design = np.load(RES / "pc_multiregion_design.npz", allow_pickle=True)
    if not np.array_equal(design["cell_ids"].astype(str), names):
        raise RuntimeError("Raw subset and model-design barcode order differ")
    rank = sp.csr_matrix(
        (design["X_data"], design["X_indices"], design["X_indptr"]),
        shape=tuple(int(v) for v in design["X_shape"]),
    )
    targets = design["target_percentiles"].astype(np.float32)
    model = np.load(MODEL)
    cols = model["cols"].astype(np.int32)
    score_a = (
        rank[:, cols] @ model["coef_A"][: len(cols)]
        + targets @ model["coef_A"][len(cols) :]
        + float(model["intercept_A"][0])
    )
    score_b = rank[:, cols] @ model["coef_B"] + float(model["intercept_B"][0])
    pa, pb = np.asarray(score_a) >= 0, np.asarray(score_b) >= 0

    marker_raw = {}
    detected = []
    marker_positions = {}
    for marker in MARKERS:
        pos = np.flatnonzero(genes == marker)
        marker_positions[marker] = pos.astype(int).tolist()
        if len(pos) != 1:
            raise RuntimeError(f"{marker} occurs {len(pos)} times in feature_name")
        raw = matrix[:, int(pos[0])].toarray().ravel().astype(float)
        marker_raw[marker] = raw
        detected.append(raw > 0)
    detected = np.vstack(detected).T
    canonical = detected.sum(axis=1)
    library = np.asarray(matrix.sum(axis=1)).ravel()
    n_features = np.asarray((matrix > 0).sum(axis=1)).ravel()

    strata = [
        ("All SN neurons", "All", "All", np.ones(len(obs), dtype=bool)),
        ("Author dopaminergic", "All", "Dopaminergic", author == "Dopaminergic"),
        ("Author GABA-SN", "All", "GABA-SN", author == "GABA-SN"),
        (
            "PD author dopaminergic",
            "Parkinson disease",
            "Dopaminergic",
            (disease == "Parkinson disease") & (author == "Dopaminergic"),
        ),
        (
            "Control author dopaminergic",
            "normal",
            "Dopaminergic",
            (disease == "normal") & (author == "Dopaminergic"),
        ),
        (
            "PD author GABA-SN",
            "Parkinson disease",
            "GABA-SN",
            (disease == "Parkinson disease") & (author == "GABA-SN"),
        ),
        (
            "Control author GABA-SN",
            "normal",
            "GABA-SN",
            (disease == "normal") & (author == "GABA-SN"),
        ),
    ]

    depth_rows = []
    marker_rows = []
    for label, disease_label, author_label, mask in strata:
        n = int(mask.sum())
        depth_rows.append(
            {
                "stratum": label,
                "disease_group": disease_label,
                "author_label": author_label,
                "n_nuclei": n,
                "median_umi": float(np.median(library[mask])),
                "median_detected_genes": float(np.median(n_features[mask])),
                "A_positive_n": int(pa[mask].sum()),
                "A_positive_pct": float(100 * pa[mask].mean()),
                "B_positive_n": int(pb[mask].sum()),
                "B_positive_pct": float(100 * pb[mask].mean()),
            }
        )
        row = {
            "stratum": label,
            "disease_group": disease_label,
            "author_label": author_label,
            "n_nuclei": n,
        }
        for marker in MARKERS:
            count = int((marker_raw[marker][mask] > 0).sum())
            row[f"{marker}_detected_n"] = count
            row[f"{marker}_detected_pct"] = float(100 * count / n)
        row["any_canonical_n"] = int((canonical[mask] >= 1).sum())
        row["any_canonical_pct"] = float(100 * (canonical[mask] >= 1).mean())
        row["all_four_n"] = int((canonical[mask] == 4).sum())
        row["all_four_pct"] = float(100 * (canonical[mask] == 4).mean())
        marker_rows.append(row)

    depth = pd.DataFrame(depth_rows)
    markers = pd.DataFrame(marker_rows)
    depth.to_csv(OUT / "low_recall_depth_and_calls.csv", index=False)
    markers.to_csv(OUT / "low_recall_marker_detection.csv", index=False)

    da = author == "Dopaminergic"
    summary = {
        "source_matrix": {
            "n_cells": int(len(names)),
            "n_features": int(len(genes)),
            "unique_barcodes": int(len(set(names))),
            "all_region_SN": bool(obs["region"].astype(str).eq("SN").all()),
            "all_tissue_substantia_nigra": bool(
                obs["tissue"].astype(str).eq("substantia nigra").all()
            ),
            "author_label_counts": obs["author_cell_type"].value_counts().to_dict(),
            "disease_counts": obs["disease"].value_counts().to_dict(),
            "marker_feature_positions": marker_positions,
            "matrix_nnz": int(matrix.nnz),
            "counts_integer_valued": bool(np.all(matrix.data == np.floor(matrix.data))),
        },
        "traceability": {
            "subset_rows": int(len(names)),
            "model_design_rows": int(len(design["cell_ids"])),
            "barcode_order_exact_match": True,
            "unmatched_model_rows": 0,
            "pooled_A_positive": int(pa.sum()),
            "pooled_B_positive": int(pb.sum()),
            "author_DA_A_recall_n": int(pa[da].sum()),
            "author_DA_B_recall_n": int(pb[da].sum()),
            "author_DA_n": int(da.sum()),
            "author_DA_A_recall_pct": float(100 * pa[da].mean()),
            "author_DA_B_recall_pct": float(100 * pb[da].mean()),
        },
        "interpretation_boundary": (
            "The audit rules out a barcode-order, feature-name, tissue-selection, "
            "or denominator substitution error in the analyzed subset. It does not "
            "identify a causal technical mechanism for low recall; sparse nuclear "
            "marker detection, platform calibration, and reference-shift effects "
            "remain possible and non-exclusive explanations."
        ),
    }
    (OUT / "low_recall_traceability.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(depth.to_string(index=False))
    print(markers.to_string(index=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
