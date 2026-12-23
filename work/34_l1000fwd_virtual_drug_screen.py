#!/usr/bin/env python3
"""Query the public L1000FWD academic API with donor-level PD signatures."""

from __future__ import annotations

import concurrent.futures
import gzip
import json
import time
import urllib.parse
from pathlib import Path

import pandas as pd
import requests


ROOT = Path(__file__).resolve().parents[1]
DONOR_DIR = ROOT / "work/results/donor_signature"
LINCS_DIR = ROOT / "work/data/lincs/metadata"
OUTDIR = ROOT / "work/results/virtual_drug_screen"
BASE = "https://maayanlab.cloud/L1000FWD"


def load_queries():
    files = {
        "primary_top50_t": (
            "primary_PD_vs_control_age_sex_known_age.csv.gz",
            50,
        ),
        "primary_top100_t": (
            "primary_PD_vs_control_age_sex_known_age.csv.gz",
            100,
        ),
        "min50_top100_t": (
            "sensitivity_age_sex_age_sex_min50_da.csv.gz",
            100,
        ),
        "all101_top100_t": (
            "sensitivity_age_sex_sex_only_all101.csv.gz",
            100,
        ),
    }
    queries = {}
    for name, (filename, n) in files.items():
        table = pd.read_csv(DONOR_DIR / filename).sort_values("t")
        queries[name] = {
            "down_genes": table.head(n)["gene"].tolist(),
            "up_genes": table.tail(n)["gene"].tolist(),
        }
    return queries


def get_signature_metadata(sig_id, retries=4):
    url = f"{BASE}/sig/{urllib.parse.quote(sig_id, safe='')}"
    for attempt in range(retries):
        try:
            response = requests.get(url, timeout=60)
            response.raise_for_status()
            payload = response.json()
            return {
                key: payload.get(key)
                for key in [
                    "sig_id",
                    "pert_id",
                    "pert_desc",
                    "cell_id",
                    "pert_dose",
                    "pert_time",
                    "pvalue",
                ]
            }
        except Exception:
            time.sleep(2 + 2 * attempt)
    raise RuntimeError(f"Could not retrieve signature metadata: {sig_id}")


def load_pert_names():
    names = {}
    for path in LINCS_DIR.glob("*pert_info*.txt.gz"):
        try:
            with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
                for row in pd.read_csv(handle, sep="\t", dtype=str).fillna("").to_dict(
                    "records"
                ):
                    if row.get("pert_id"):
                        names.setdefault(row["pert_id"], row.get("pert_iname", ""))
        except Exception:
            continue
    return names


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    queries = load_queries()
    pert_names = load_pert_names()
    run_summary = []
    long_rows = []

    for query_name, payload in queries.items():
        response = requests.post(
            f"{BASE}/sig_search", json=payload, timeout=120
        )
        response.raise_for_status()
        result_id = response.json()["result_id"]
        result = requests.get(
            f"{BASE}/result/topn/{result_id}", timeout=120
        )
        result.raise_for_status()
        ranking = result.json()
        raw_path = OUTDIR / f"{query_name}_raw.json"
        raw_path.write_text(
            json.dumps(
                {
                    "query": payload,
                    "result_id": result_id,
                    "ranking": ranking,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        sig_ids = [x["sig_id"] for x in ranking["opposite"]]
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            metadata = list(pool.map(get_signature_metadata, sig_ids))
        meta_by_id = {x["sig_id"]: x for x in metadata}
        for rank, x in enumerate(ranking["opposite"], start=1):
            meta = meta_by_id[x["sig_id"]]
            row = {
                "query": query_name,
                "opposite_rank": rank,
                **x,
                **{
                    k: meta[k]
                    for k in [
                        "pert_id",
                        "pert_desc",
                        "cell_id",
                        "pert_dose",
                        "pert_time",
                    ]
                },
            }
            row["pert_iname"] = pert_names.get(row["pert_id"], "")
            long_rows.append(row)
        qvals = [x["qvals"] for x in ranking["opposite"]]
        run_summary.append(
            {
                "query": query_name,
                "n_up": len(payload["up_genes"]),
                "n_down": len(payload["down_genes"]),
                "n_opposite_returned": len(ranking["opposite"]),
                "min_q": min(qvals),
                "q_lt_0.05": sum(x < 0.05 for x in qvals),
                "q_lt_0.10": sum(x < 0.10 for x in qvals),
                "q_lt_0.25": sum(x < 0.25 for x in qvals),
                "best_combined_score": ranking["opposite"][0]["combined_scores"],
                "result_id": result_id,
            }
        )
        time.sleep(1)

    long = pd.DataFrame(long_rows)
    long.to_csv(
        OUTDIR / "l1000fwd_opposite_top50_signatures.csv.gz",
        index=False,
        compression="gzip",
    )
    # Aggregate signature hits to perturbagen within each query first.
    per_query = (
        long.sort_values(["query", "pert_id", "combined_scores"])
        .groupby(["query", "pert_id"], as_index=False)
        .agg(
            pert_iname=("pert_iname", "first"),
            pert_desc=("pert_desc", "first"),
            best_combined_score=("combined_scores", "min"),
            best_q=("qvals", "min"),
            best_p=("pvals", "min"),
            best_opposite_rank=("opposite_rank", "min"),
            cell_lines=("cell_id", lambda x: ",".join(sorted(set(x)))),
            assays=("sig_id", "size"),
        )
    )
    candidates = (
        per_query.groupby("pert_id", as_index=False)
        .agg(
            pert_iname=("pert_iname", "first"),
            pert_desc=("pert_desc", "first"),
            queries_in_top50=("query", "nunique"),
            median_best_combined=("best_combined_score", "median"),
            best_combined=("best_combined_score", "min"),
            median_best_q=("best_q", "median"),
            best_q=("best_q", "min"),
            best_rank_across_queries=("best_opposite_rank", "min"),
            cell_lines=("cell_lines", lambda x: ",".join(sorted(set(",".join(x).split(","))))),
        )
        .sort_values(
            ["queries_in_top50", "best_combined", "best_q"],
            ascending=[False, True, True],
        )
    )
    candidates.to_csv(
        OUTDIR / "l1000fwd_candidate_aggregation.csv", index=False
    )
    summary = {
        "runs": run_summary,
        "unique_perturbagens_in_any_top50": int(long["pert_id"].nunique()),
        "perturbagens_in_all_four_top50": int(
            (candidates["queries_in_top50"] == 4).sum()
        ),
        "perturbagens_with_any_q_lt_0.05": int(
            (candidates["best_q"] < 0.05).sum()
        ),
        "top_aggregated": candidates.head(20).to_dict("records"),
    }
    (OUTDIR / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
