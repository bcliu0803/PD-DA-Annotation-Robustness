#!/usr/bin/env python3
"""Reconstruct observable GSE243639 neuronal filtering from author workbooks."""
import collections, csv, gzip, json, os, zipfile
import xml.etree.ElementTree as ET
import pandas as pd

ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES=os.path.join(ROOT,"work","results"); WB=os.path.join(ROOT,"work","feasibility","GSE243639_UMAP_coordinates.xlsx")

def read_sheet(z,ss,name):
    ns="{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"; out=[]
    with z.open(name) as f:
        for ev,el in ET.iterparse(f,events=("end",)):
            if el.tag==ns+"row":
                vals=[]
                for c in el.findall(ns+"c"):
                    v=c.find(ns+"v"); txt="" if v is None else v.text
                    if c.attrib.get("t")=="s" and txt: txt=ss[int(txt)]
                    vals.append(txt)
                out.append(vals); el.clear()
    return [dict(zip(out[0],r)) for r in out[1:]]

def main():
    with zipfile.ZipFile(WB) as z:
        ns="{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"; root=ET.fromstring(z.read("xl/sharedStrings.xml"))
        ss=["".join(t.text or "" for t in si.iter(ns+"t")) for si in root]
        high=read_sheet(z,ss,"xl/worksheets/sheet1.xml"); final=read_sheet(z,ss,"xl/worksheets/sheet4.xml")
    hs=[r for r in high if r["IDENT"]=="Neurons"]; hmap={r["CELL_ID"]:r for r in hs}; fmap={r["CELL_ID"]:r for r in final}
    rows=[]
    for d in sorted(set(c.split("_")[0] for c in hmap)):
        h=[c for c in hmap if c.startswith(d+"_")]; f=[c for c in fmap if c.startswith(d+"_")]
        miss=[c for c in h if c not in fmap]
        rows.append({"donor":d,"high_level_neurons":len(h),"final_neuronal_subclusters":len(f),"removed_total":len(miss),
                     "removed_pct":100*len(miss)/len(h),"explicit_single_donor_deletion":188 if d=="s.0147" else 0,
                     "other_unlabelled_neuron_qc_loss":len(miss)-(188 if d=="s.0147" else 0)})
    df=pd.DataFrame(rows); df.to_csv(os.path.join(RES,"discovery_autor_qc_reconstruction.csv"),index=False,encoding="utf-8-sig")
    out={"initial_nuclei_reported":173197,"high_quality_nuclei_final":83484,"high_level_neurons":len(hs),"neuronal_subcluster_cells":len(final),
         "difference":len(hs)-len(final),"difference_pct":100*(len(hs)-len(final))/len(hs),
         "s0147_high_level":int(df.loc[df.donor=="s.0147","high_level_neurons"].iloc[0]),"s0147_final":int(df.loc[df.donor=="s.0147","final_neuronal_subclusters"].iloc[0]),
         "s0147_total_removed":int(df.loc[df.donor=="s.0147","removed_total"].iloc[0]),"explicit_s0147_single_donor_deletion":188,
         "s0147_other_loss":int(df.loc[df.donor=="s.0147","other_unlabelled_neuron_qc_loss"].iloc[0]),
         "other_donors_removed":int(df.loc[df.donor!="s.0147","removed_total"].sum()),
         "all_other_unlabelled_losses":int(df["other_unlabelled_neuron_qc_loss"].sum()),
         "interpretation":"Observable decomposition is exact; which additional 1347 nuclei were removed cannot be identified without author neuron-subclustering code. The prespecified 188 s.0147 deletion is a subset of the 283 missing s.0147 high-level neurons."}
    with open(os.path.join(RES,"discovery_author_qc_reconstruction.json"),"w",encoding="utf-8") as fh: json.dump(out,fh,ensure_ascii=False,indent=2)
    print(json.dumps(out,ensure_ascii=False,indent=2))

if __name__=="__main__": main()
