#!/usr/bin/env python3
"""Extract raw counts of reserved identity, neuronal and glial markers for
GSE243639 high-level neurons without reloading the full dense matrix."""
import gzip, json, os, zipfile, xml.etree.ElementTree as ET
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "work", "results")
WB = os.path.join(ROOT, "work", "feasibility", "GSE243639_UMAP_coordinates.xlsx")
COUNTS = os.path.join(ROOT, "work", "data", "discovery", "GSE243639_Filtered_count_table.stable.csv.gz")
PANEL = ["PITX3", "FOXA2", "EN1", "LMX1B", "KCNJ6", "NR4A2", "AGTR1",
         "SNAP25", "SYT1", "RBFOX3", "AQP4", "SLC1A3", "CD74", "MOBP", "MBP", "PLP1"]


def main():
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    with zipfile.ZipFile(WB) as z:
        root = ET.fromstring(z.read("xl/sharedStrings.xml"))
        ss = ["".join(t.text or "" for t in si.iter(ns + "t")) for si in root]
        rows = []
        with z.open("xl/worksheets/sheet1.xml") as f:
            for ev, el in ET.iterparse(f, events=("end",)):
                if el.tag == ns + "row":
                    vals = []
                    for c in el.findall(ns + "c"):
                        v = c.find(ns + "v"); txt = "" if v is None else v.text
                        if c.attrib.get("t") == "s" and txt: txt = ss[int(txt)]
                        vals.append(txt)
                    rows.append(vals); el.clear()
    header = rows[0]; data = [dict(zip(header, r)) for r in rows[1:]]
    selected_pos = np.array([i for i, r in enumerate(data) if r["IDENT"] == "Neurons"], dtype=np.int64)
    cell_ids = [data[i]["CELL_ID"] for i in selected_pos]
    print("selected", len(selected_pos), "positions", selected_pos[:3], selected_pos[-3:], flush=True)
    found = {}
    with gzip.open(COUNTS, "rb") as f:
        hdr = f.readline()
        for line_no, line in enumerate(f, start=1):
            comma = line.find(b",")
            if comma < 0: continue
            gene = line[:comma].strip().strip(b'"').decode("utf-8", errors="replace")
            if gene in PANEL:
                vals = np.fromstring(line[comma + 1 :].decode("ascii"), sep=",", dtype=np.float32)
                if len(vals) != len(data):
                    raise RuntimeError(f"{gene}: parsed {len(vals)} values, expected {len(data)}")
                found[gene] = vals[selected_pos].copy()
                print("found", gene, "row", line_no, "nnz neurons", int(np.sum(vals[selected_pos] > 0)), flush=True)
                if len(found) == len(PANEL):
                    break
    missing = [g for g in PANEL if g not in found]
    if missing: raise RuntimeError("panel genes missing: " + str(missing))
    counts = np.stack([found[g] for g in PANEL], axis=1).astype(np.float32)
    np.savez_compressed(os.path.join(RES, "discovery_panel_counts.npz"), counts=counts, genes=np.array(PANEL),
                        cell_ids=np.array(cell_ids, dtype=object))
    with open(os.path.join(RES, "discovery_panel_summary.json"), "w", encoding="utf-8") as fh:
        json.dump({"n_cells": len(cell_ids), "genes": PANEL, "nonzero": {g: int(np.sum(found[g] > 0)) for g in PANEL}}, fh, indent=2)
    print("DONE", {g: int(np.sum(found[g] > 0)) for g in PANEL}, flush=True)


if __name__ == "__main__":
    main()
