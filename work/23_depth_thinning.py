#!/usr/bin/env python3
"""V4 core depth sensitivity: binomial UMI thinning at 25/50/75/100%,
rank reconstruction and frozen final-model scoring."""
import collections, gzip, json, os, time
import xml.etree.ElementTree as ET, zipfile
import numpy as np, pandas as pd
from scipy import sparse, stats
import h5py

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "work", "results")
COUNTS = os.path.join(ROOT, "work", "data", "discovery", "GSE243639_Filtered_count_table.stable.csv.gz")
WB = os.path.join(ROOT, "work", "feasibility", "GSE243639_UMAP_coordinates.xlsx")
HGNC = os.path.join(ROOT, "work", "data", "reference", "hgnc_complete_set.txt")
FRACTIONS = [0.25, 0.50, 0.75, 1.0]
TARGETS = ["TH", "SLC6A3", "DDC", "SLC18A2"]
EXCLUDE = set(TARGETS + ["PITX3", "FOXA2", "EN1", "LMX1B", "KCNJ6", "SNAP25", "SYT1", "RBFOX3", "NR4A2"])


def selected_positions():
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    with zipfile.ZipFile(WB) as z:
        root = ET.fromstring(z.read("xl/sharedStrings.xml")); ss = ["".join(t.text or "" for t in si.iter(ns+"t")) for si in root]
        rows = []
        with z.open("xl/worksheets/sheet1.xml") as f:
            for ev, el in ET.iterparse(f, events=("end",)):
                if el.tag == ns+"row":
                    vals=[]
                    for c in el.findall(ns+"c"):
                        v=c.find(ns+"v"); txt="" if v is None else v.text
                        if c.attrib.get("t")=="s" and txt: txt=ss[int(txt)]
                        vals.append(txt)
                    rows.append(vals); el.clear()
    data=[dict(zip(rows[0],r)) for r in rows[1:]]
    return [i for i,r in enumerate(data) if r["IDENT"]=="Neurons"]


def welch(a,b):
    a,b=np.asarray(a,float),np.asarray(b,float); diff=a.mean()-b.mean(); va,vb=a.var(ddof=1)/len(a),b.var(ddof=1)/len(b); se=np.sqrt(va+vb); df=(va+vb)**2/(va**2/(len(a)-1)+vb**2/(len(b)-1)); t,p=stats.ttest_ind(a,b,equal_var=False); tc=stats.t.ppf(.975,df)
    return {"PD_mean":float(a.mean()),"CTRL_mean":float(b.mean()),"Delta":float(diff),"SE":float(se),"df":float(df),"p":float(p),"CI95":[float(diff-tc*se),float(diff+tc*se)]}


def main():
    started=time.time(); sel=selected_positions(); n=len(sel); print("selected",n,flush=True)
    reader=pd.read_csv(COUNTS,compression="gzip",engine="c",chunksize=200,usecols=[0]+[p+1 for p in sel],index_col=0,low_memory=False)
    rr,cc,dd,gene_names=[],[],[],[]; offset=0
    for chunk in reader:
        names=chunk.index.astype(str).to_numpy(); arr=chunk.to_numpy(); r,c=np.nonzero(arr)
        if len(r): rr.append(c.astype(np.int32)); cc.append((r+offset).astype(np.int32)); dd.append(arr[r,c].astype(np.float32))
        gene_names.extend(names.tolist()); offset+=len(names)
        if offset%5000==0: print("read genes",offset,"elapsed",round(time.time()-started,1),flush=True)
    raw=sparse.coo_matrix((np.concatenate(dd),(np.concatenate(rr),np.concatenate(cc))),shape=(n,len(gene_names)),dtype=np.float32).tocsr(); raw.sum_duplicates(); raw.sort_indices(); print("raw",raw.shape,raw.nnz,flush=True)
    # HGNC approved + unique alias mapping
    h=pd.read_csv(HGNC,sep="\t",dtype=str,low_memory=False); pc=h[h.locus_group=="protein-coding gene"]; approved=set(pc.symbol.dropna()); alias=collections.defaultdict(set)
    for _,r in pc.iterrows():
        for colname in ("alias_symbol","prev_symbol"):
            if pd.notna(r[colname]):
                for x in str(r[colname]).split("|"):
                    x=x.strip()
                    if x and x not in approved: alias[x].add(r.symbol)
    uniq={x:next(iter(v)) for x,v in alias.items() if len(v)==1}; mapper=lambda g:g if g in approved else uniq.get(g)
    genes=np.array(gene_names,dtype=object); approved_raw=np.array([mapper(g) for g in genes],dtype=object); valid=np.zeros(len(genes),bool); seen=set()
    for i,a in enumerate(approved_raw):
        if a is not None and a not in EXCLUDE and not a.startswith("MT-") and not a.startswith("RPL") and not a.startswith("RPS") and a not in seen: valid[i]=True; seen.add(a)
    pool=np.load(os.path.join(RES,"pc_pool_genes.npy"),allow_pickle=True).astype(str); plook={g:i for i,g in enumerate(pool)}; pool_map=np.full(len(genes),-1,np.int32)
    for i,a in enumerate(approved_raw):
        if valid[i] and a in plook: pool_map[i]=plook[a]
    target_idx=np.array([int(np.where(approved_raw==g)[0][0]) for g in TARGETS],np.int64)
    model=np.load(os.path.join(ROOT,"work","models","pc_a1e-4_conv","final_models.npz")); cols=model["cols"].astype(np.int32); coefA=model["coef_A"].astype(np.float32); coefB=model["coef_B"].astype(np.float32); intA=float(model["intercept_A"][0]); intB=float(model["intercept_B"][0])
    orig=np.load(os.path.join(RES,"discovery_neuron_design.npz"),allow_pickle=True); donor=orig["donor_ids"].astype(str); diag=orig["diagnosis"].astype(str)
    results={}
    for frac in FRACTIONS:
        if frac==1.0:
            data=raw.data.copy(); indptr=raw.indptr.copy(); indices=raw.indices.copy()
        else:
            rng=np.random.default_rng(20261222+int(frac*100)); thin=rng.binomial(raw.data.astype(np.int32),frac).astype(np.float32)
            x=sparse.csr_matrix((thin,raw.indices.copy(),raw.indptr.copy()),shape=raw.shape); x.eliminate_zeros(); data=x.data; indptr=x.indptr; indices=x.indices
        tp=np.zeros((n,4),np.float32); oc,od,op=[],[],[0]
        for i in range(n):
            a,b=int(indptr[i]),int(indptr[i+1]); inds=indices[a:b].astype(np.int64,copy=False); vals=data[a:b]
            # target percentile relative to full detected background including targets? Targets excluded from background like training.
            sb=np.sort(vals[valid[inds]]); nbg=len(sb)
            for j,gi in enumerate(target_idx):
                pos=int(np.searchsorted(inds,gi))
                if pos<len(inds) and inds[pos]==gi and vals[pos]>0:
                    xval=float(vals[pos]); l=int(np.searchsorted(sb,xval,"left")); r=int(np.searchsorted(sb,xval,"right")); tp[i,j]=(l+.5*(r-l))/(nbg+1.0)
            pm=pool_map[inds]; msk=pm>=0; cols_i=pm[msk]; cv=vals[msk]
            if len(cv)==0: op.append(op[-1]); continue
            l=np.searchsorted(sb,cv,"left"); r=np.searchsorted(sb,cv,"right"); ranks=((l+.5*(r-l))/(nbg+1.0)).astype(np.float32); order=np.argsort(cols_i); cols_i=cols_i[order]; ranks=ranks[order]
            oc.append(cols_i.astype(np.int32)); od.append(ranks); op.append(op[-1]+len(cols_i))
        X=sparse.csr_matrix((np.concatenate(od),np.concatenate(oc),np.array(op,dtype=np.int64)),shape=(n,len(pool)),dtype=np.float32); Xk=X[:,cols]
        sa=np.asarray(Xk@coefA[:len(cols)]+tp@coefA[len(cols):]+intA).ravel(); sb_score=np.asarray(Xk@coefB+intB).ravel(); pa=sa>=0; pb=sb_score>=0
        rows=[]
        for d in sorted(set(donor)):
            m=donor==d; N=int(m.sum()); A=int(pa[m].sum()); B=int(pb[m].sum()); rows.append({"donor":d,"diagnosis":diag[m][0],"N":N,"pA":100*A/N,"pB":100*B/N,"d":100*(B-A)/N,"flips":int(np.sum(pa[m]!=pb[m]))})
        df=pd.DataFrame(rows); pdv=df[df.diagnosis=="PD"]; ctv=df[df.diagnosis=="CTRL"]
        results[str(frac)]={"label":f"{int(frac*100)}% UMI retained","nCount_median":float(np.median(np.diff(indptr)) if False else np.median(np.asarray(raw.sum(axis=1)).ravel()*frac)),"mean_nonzero_genes_per_neuron":float(np.mean(np.diff(indptr))),"label_flips":int(df.flips.sum()),"pA_contrast":welch(pdv.pA,ctv.pA),"pB_contrast":welch(pdv.pB,ctv.pB),"Delta":welch(pdv.d,ctv.d)}
        print("finished fraction",frac,results[str(frac)]["Delta"],flush=True)
    with open(os.path.join(RES,"depth_thinning_results.json"),"w",encoding="utf-8") as fh: json.dump(results,fh,ensure_ascii=False,indent=2)
    print(json.dumps(results,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
