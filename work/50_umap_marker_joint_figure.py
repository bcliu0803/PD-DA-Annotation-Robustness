#!/usr/bin/env python3
"""Joint single-nucleus UMAP with author labels and DA marker expression."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp


ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "work/results"
FIG = RES / "figures"
OUT = RES / "umap_markers"
SUBSET = ROOT / "work/data/multiregion_pd_subset/multiregion_PD_SN_neurons_raw.h5ad"
OBS = ROOT / "work/data/multiregion_pd_subset/multiregion_PD_SN_neurons_obs.csv"
FULL = ROOT / "work/data/MultiRegion_PD_subsampled.h5ad"
MARKERS = ["TH", "SLC6A3", "DDC", "SLC18A2", "ALDH1A1", "AGTR1"]


def decode(x):
    return x.decode("utf-8", "replace") if isinstance(x, bytes) else str(x)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    obs = pd.read_csv(OBS)
    names = obs["bpcells_name"].astype(str).to_numpy()
    target = set(names)
    found = {}
    with h5py.File(FULL, "r") as h:
        ids = h["obs"]["bpcells_name"]
        for start in range(0, len(ids), 200000):
            stop = min(len(ids), start + 200000)
            block = ids[start:stop]
            for i, value in enumerate(block):
                s = decode(value)
                if s in target:
                    found[s] = start + i
        idx = np.array([found[n] for n in names], dtype=np.int64)
        umap = h["obsm"]["X_umap"][idx]
    if len(found) != len(names):
        raise RuntimeError(f"matched {len(found)} of {len(names)} cells")
    np.save(OUT / "umap_subset_coordinates.npy", umap)

    with h5py.File(SUBSET, "r") as h:
        x = h["X"]
        matrix = sp.csr_matrix(
            (np.asarray(x["data"][:], dtype=np.float32),
             np.asarray(x["indices"][:], dtype=np.int32),
             np.asarray(x["indptr"][:], dtype=np.int64)),
            shape=(len(names), int(h["var"]["_index"]["values"].shape[0])),
        )
        group = h["var"]["feature_name"]
        cats = np.array([decode(v) for v in group["categories"][:]], dtype=object)
        codes = group["codes"][:]
        genes = np.where(codes >= 0, cats[np.maximum(codes, 0)], "").astype(str)
    lib = np.asarray(matrix.sum(axis=1)).ravel()
    expr = {}
    detected = {}
    stats = {}
    for marker in MARKERS:
        pos = np.flatnonzero(genes == marker)
        if len(pos) == 0:
            raise RuntimeError(f"missing marker {marker}")
        raw = matrix[:, int(pos[0])].toarray().ravel().astype(float)
        marker_expr = np.log1p(raw / np.maximum(lib, 1) * 1e4)
        expr[marker] = marker_expr
        detected[marker] = raw > 0
        stats[marker] = {
            "detected_n": int((raw > 0).sum()),
            "detected_pct": float(100 * (raw > 0).mean()),
            "positive_mean_log1p_cp10k": float(marker_expr[raw > 0].mean()),
            "p99_all_nuclei": float(np.quantile(marker_expr, 0.99)),
            "p99_nonzero": float(np.quantile(marker_expr[raw > 0], 0.99)),
            "nonzero_max": float(marker_expr[raw > 0].max()),
        }
    co_counts = np.sum(
        np.vstack([detected[m] > 0 for m in ["TH", "SLC6A3", "DDC", "SLC18A2"]]),
        axis=0,
    )
    stats["_canonical_co_detection_counts"] = {
        str(k): int((co_counts == k).sum()) for k in range(5)
    }
    pd.DataFrame(expr).to_csv(OUT / "marker_log1p_cp10k.csv.gz", index=False, compression="gzip")
    (OUT / "marker_summary.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    fig, axes = plt.subplots(2, 4, figsize=(14.2, 7.1))
    axes = axes.ravel()
    ax = axes[0]
    author = obs["author_cell_type"].astype(str).to_numpy()
    da = author == "Dopaminergic"
    ax.scatter(umap[da, 0], umap[da, 1], s=1.05, c="#D55E00", linewidths=0,
               alpha=.42, label=f"Dopaminergic ({int(da.sum()):,})")
    ax.scatter(umap[~da, 0], umap[~da, 1], s=1.5, c="#0072B2", linewidths=0,
               alpha=.80, label=f"GABA-SN ({int((~da).sum()):,})")
    ax.set_title("A  Author labels", loc="left", fontweight="bold")
    ax.legend(fontsize=6.4, markerscale=4, frameon=False, loc="best")
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlabel("UMAP 1"); ax.set_ylabel("UMAP 2")
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    for k, marker in enumerate(MARKERS, start=1):
        ax = axes[k]
        values = expr[marker]
        order = np.argsort(values)
        vmax = float(stats[marker]["p99_nonzero"])
        sc = ax.scatter(umap[order, 0], umap[order, 1], c=values[order], s=1.05,
                        cmap="magma_r", vmin=0, vmax=vmax, linewidths=0,
                        alpha=.82, rasterized=True)
        ax.set_title(f"{chr(65+k)}  {marker}  ({stats[marker]['detected_pct']:.1f}% detected)",
                     loc="left", fontweight="bold", fontsize=9)
        cb = fig.colorbar(sc, ax=ax, fraction=.045, pad=.01)
        cb.ax.tick_params(labelsize=6)
        cb.set_label("log1p(CP10K)", fontsize=6)
    ax = axes[7]
    co_detect = np.sum(
        np.vstack([detected[m] for m in ["TH", "SLC6A3", "DDC", "SLC18A2"]]),
        axis=0,
    )
    order = np.argsort(co_detect)
    sc = ax.scatter(
        umap[order, 0], umap[order, 1], c=co_detect[order], s=1.05,
        cmap="viridis", vmin=0, vmax=4, linewidths=0, alpha=.82,
        rasterized=True,
    )
    ax.set_title(
        f"H  Canonical DA marker genes detected ({int((co_detect > 0).sum()):,} nuclei ≥1)",
        loc="left", fontweight="bold", fontsize=8.5,
    )
    cb = fig.colorbar(sc, ax=ax, fraction=.045, pad=.01, ticks=[0, 1, 2, 3, 4])
    cb.ax.tick_params(labelsize=6)
    cb.set_label("Number detected", fontsize=6)
    fig.suptitle("Substantia-nigra neurons on the multi-region PD atlas UMAP", y=1.01,
                 fontsize=12, fontweight="bold")
    fig.tight_layout(w_pad=.5, h_pad=1.0)
    fig.savefig(FIG / "FigPC11_umap_author_markers.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
