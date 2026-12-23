#!/usr/bin/env python3
"""Complete M-E3 random-retraining control (100 matched random four-gene sets)."""
import argparse, json, os, time
import numpy as np, pandas as pd
from scipy import sparse
from sklearn.linear_model import SGDClassifier

ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES=os.path.join(ROOT,"work","results"); N_DRAWS=100; ALPHA=1e-4; MAX_ITER=80; SEED=20261221; CAP=2000

def welch(a,b):
    from scipy import stats
    a,b=np.asarray(a,float),np.asarray(b,float); diff=a.mean()-b.mean(); va,vb=a.var(ddof=1)/len(a),b.var(ddof=1)/len(b); se=np.sqrt(va+vb); df=(va+vb)**2/(va**2/(len(a)-1)+vb**2/(len(b)-1)); t,p=stats.ttest_ind(a,b,equal_var=False); tc=stats.t.ppf(.975,df)
    return {"Delta":float(diff),"CI95":[float(diff-tc*se),float(diff+tc*se)],"p":float(p)}

def select_rows(y,donor_raw):
    remap=np.full(256,-1,dtype=int)
    for new,old in enumerate([5,6,7,8,9,15,16,17]): remap[old]=new
    donor=remap[donor_raw]; rng=np.random.default_rng(SEED); chosen=[]; counts={}
    for cls in (0,1):
        for d in range(8):
            idx=np.flatnonzero((y==cls)&(donor==d))
            if len(idx)>CAP: idx=np.sort(rng.choice(idx,CAP,replace=False))
            chosen.append(idx); counts[(d,cls)]=len(idx)
    rows=np.concatenate(chosen); n=len(rows); w=np.empty(n)
    cur=0
    for cls in (0,1):
        for d in range(8):
            nn=counts[(d,cls)]; w[cur:cur+nn]=n/(16.0*nn); cur+=nn
    return rows,w

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--draws",type=int,default=N_DRAWS); ap.add_argument("--tag",default="main"); args=ap.parse_args()
    rng=np.random.default_rng(SEED); started=time.time()
    # Load only final reference columns to reduce memory.
    m=np.load(os.path.join(ROOT,"work","models","pc_a1e-4_conv","final_models.npz")); cols=m["cols"].astype(np.int32); coefA=m["coef_A"].astype(np.float32); target_coef=coefA[len(cols):]; inter=float(m["intercept_A"][0])
    ref=np.load(os.path.join(RES,"pc_reference_design.npz"),allow_pickle=True); Xref=sparse.csr_matrix((ref["X_data"],ref["X_indices"],ref["X_indptr"]),shape=tuple(int(x) for x in ref["X_shape"])); Xr=Xref[:,cols]; del Xref
    y=ref["labels"].astype(np.int8); rows,w=select_rows(y,ref["donor_idx"].astype(np.int16)); targets_ref=ref["target_percentiles"].astype(np.float32); del ref
    disc=np.load(os.path.join(RES,"pc_discovery_design.npz"),allow_pickle=True); Xd=sparse.csr_matrix((disc["X_data"],disc["X_indices"],disc["X_indptr"]),shape=tuple(int(x) for x in disc["X_shape"]))[:,cols]; td=disc["target_percentiles"].astype(np.float32); donor=disc["donor_ids"].astype(str); orig=np.load(os.path.join(RES,"discovery_neuron_design.npz"),allow_pickle=True); diag=orig["diagnosis"].astype(str)
    # Baseline A prediction from frozen final model.
    base_score=np.asarray(Xd@coefA[:len(cols)]+td@target_coef+inter).ravel(); base=base_score>=0
    # Match candidates by average control detection for each target.
    stats=np.load(os.path.join(RES,"reference_gene_stats.npz"),allow_pickle=True); rawgenes=stats["genes"].astype(str); tnames=["TH","SLC6A3","DDC","SLC18A2"]
    def rate(idx):
        return ((stats["detect_da"][:,idx]/stats["n_da"][:,None])+(stats["detect_nd"][:,idx]/stats["n_nd"][:,None])).mean(axis=0)/2.0
    tr=rate(np.array([int(np.where(rawgenes==g)[0][0]) for g in tnames])); rawidx=np.load(os.path.join(RES,"pc_pool_reference_rawidx.npy")).astype(np.int64)[cols]; br=rate(rawidx)
    candidates=[]
    for t in tr:
        ok=(coefA[:len(cols)]!=0)&(br>=t/1.35)&(br<=t*1.35)
        if ok.sum()<50: ok=(coefA[:len(cols)]!=0)&(np.abs(np.log((br+1e-6)/(t+1e-6)))<=0.7)
        candidates.append(np.flatnonzero(ok))
    print("target rates",tr.tolist(),"candidates",[len(x) for x in candidates],"train rows",len(rows),flush=True)
    # Pre-slice training matrices for speed; dropping four columns with sparse hstack construction.
    Xr_train=Xr[rows]; tr_train=targets_ref[rows]; ytrain=y[rows]
    draws=[]; chosen_sets=[]
    for k in range(args.draws):
        drop=np.array([int(rng.choice(c)) for c in candidates],dtype=np.int32)
        keep=np.ones(len(cols),dtype=bool); keep[drop]=False
        Xtr=sparse.hstack([Xr_train[:,keep],sparse.csr_matrix(tr_train)],format="csr")
        clf=SGDClassifier(loss="log_loss",penalty="l2",alpha=ALPHA,fit_intercept=True,max_iter=MAX_ITER,tol=1e-4,learning_rate="optimal",average=True,shuffle=True,random_state=SEED)
        clf.fit(Xtr,ytrain,sample_weight=w)
        Xdnew=sparse.hstack([Xd[:,keep],sparse.csr_matrix(td)],format="csr"); score=np.asarray(clf.decision_function(Xdnew)).ravel(); pred=score>=0
        flips=int(np.sum(pred!=base)); dd=100*(pred.astype(float)-base.astype(float)); per=[]
        for d in sorted(set(donor)):
            mask=donor==d; per.append({"donor":d,"diagnosis":diag[mask][0],"d":float(dd[mask].mean()),"flips":int(np.sum(pred[mask]!=base[mask]))})
        pdf=pd.DataFrame(per); est=welch(pdf.loc[pdf.diagnosis=="PD","d"],pdf.loc[pdf.diagnosis=="CTRL","d"])
        draws.append({"draw":k,"drop_indices":drop.tolist(),"drop_genes":[str(np.load(os.path.join(RES,"rank_pool_genes.npy"),allow_pickle=True)[0]) if False else None],"flips":flips,"Delta_pp":est["Delta"],"CI95":est["CI95"],"p":est["p"]})
        chosen_sets.append(drop.tolist())
        if (k+1)%5==0: print(f"draw {k+1}/{args.draws} elapsed={time.time()-started:.1f}s flips={flips} Delta={est['Delta']:.3f}",flush=True)
    arr_flips=np.array([x["flips"] for x in draws]); arr_delta=np.array([x["Delta_pp"] for x in draws]); arr_abs=np.abs(arr_delta)
    out={"n_draws":args.draws,"actual_retrained_B_vs_A":{"flips":64,"Delta_pp":0.4634138235333,"CI95":[-0.4404675028,1.3672951499]},"random":{"flips_min_median_max":[int(arr_flips.min()),float(np.median(arr_flips)),int(arr_flips.max())],"absDelta_median_max":[float(np.median(arr_abs)),float(arr_abs.max())],"Delta_q025_q50_q975":[float(x) for x in np.quantile(arr_delta,[.025,.5,.975])],"target_flips_empirical_percentile":float(100*np.mean(arr_flips<=64)),"target_absDelta_empirical_percentile":float(100*np.mean(arr_abs<=abs(.4634138235333)))},"draws":draws}
    with open(os.path.join(RES,f"random_retraining_control_{args.tag}.json"),"w",encoding="utf-8") as fh: json.dump(out,fh,ensure_ascii=False,indent=2)
    print(json.dumps({k:v for k,v in out.items() if k!="draws"},ensure_ascii=False,indent=2),flush=True)

if __name__=="__main__": main()
