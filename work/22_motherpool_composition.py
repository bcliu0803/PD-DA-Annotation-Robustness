#!/usr/bin/env python3
"""V4 core sensitivity: wide/strict neuronal mother pools and algebraic
composition standardization using q, u, v, including B-anchored reversal."""
import json, os
import numpy as np, pandas as pd
from scipy import sparse, stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "work", "results")
RNG_SEED = 20261222


def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    diff = a.mean() - b.mean(); va, vb = a.var(ddof=1)/len(a), b.var(ddof=1)/len(b); se = np.sqrt(va+vb)
    df = (va+vb)**2/(va**2/(len(a)-1)+vb**2/(len(b)-1)); t, p = stats.ttest_ind(a,b,equal_var=False); tc=stats.t.ppf(.975,df)
    return {"PD_mean": float(a.mean()), "CTRL_mean": float(b.mean()), "Delta": float(diff), "SE": float(se), "df": float(df), "t": float(t), "p": float(p), "CI95": [float(diff-tc*se), float(diff+tc*se)]}


def main():
    rng = np.random.default_rng(RNG_SEED)
    z = np.load(os.path.join(RES, "pc_discovery_design.npz"), allow_pickle=True)
    X = sparse.csr_matrix((z["X_data"], z["X_indices"], z["X_indptr"]), shape=tuple(int(x) for x in z["X_shape"]))
    t = z["target_percentiles"].astype(np.float32); ids = z["cell_ids"].astype(str)
    m = np.load(os.path.join(ROOT, "work", "models", "pc_a1e-4_conv", "final_models.npz")); cols=m["cols"].astype(np.int32); Xk=X[:,cols]
    sa=(Xk@m["coef_A"][:len(cols)]+t@m["coef_A"][len(cols):]+float(m["intercept_A"][0])).astype(np.float32)
    sb=(Xk@m["coef_B"]+float(m["intercept_B"][0])).astype(np.float32); pa=sa>=0; pb=sb>=0
    orig=np.load(os.path.join(RES,"discovery_neuron_design.npz"),allow_pickle=True); assert np.array_equal(ids,orig["cell_ids"].astype(str))
    donor=orig["donor_ids"].astype(str); diag=orig["diagnosis"].astype(str)
    p=np.load(os.path.join(RES,"discovery_panel_counts.npz"),allow_pickle=True); counts=p["counts"]; genes=p["genes"].astype(str); gi={g:i for i,g in enumerate(genes)}
    neural=["SNAP25","SYT1","RBFOX3"]; glial=["AQP4","SLC1A3","CD74","MOBP"]
    nm=counts[:,[gi[g] for g in neural]]>0; gm=counts[:,[gi[g] for g in glial]]>0
    masks={
        "wide_author_neurons": np.ones(len(ids),dtype=bool),
        "strict_SNAP25_SYT1_no_core_glial": (counts[:,gi["SNAP25"]]>0)&(counts[:,gi["SYT1"]]>0)&(~gm.any(axis=1)),
        "strict2_atleast2_neural_atmost1_glial": (nm.sum(axis=1)>=2)&(gm.sum(axis=1)<=1),
    }
    def donor_table(mask):
        rows=[]
        for d in sorted(set(donor)):
            dm=(donor==d)&mask; n=int(dm.sum())
            if n==0: continue
            rows.append({"donor":d,"diagnosis":diag[dm][0],"N":n,"A_pos":int(pa[dm].sum()),"B_pos":int(pb[dm].sum()),
                         "G1":int(np.sum(pa[dm]&pb[dm])),"G2":int(np.sum(pa[dm]&~pb[dm])),"G3":int(np.sum(~pa[dm]&pb[dm])),"G4":int(np.sum(~pa[dm]&~pb[dm]))})
        df=pd.DataFrame(rows); df["pA"]=100*df.A_pos/df.N; df["pB"]=100*df.B_pos/df.N; df["d"]=df.pB-df.pA; return df
    out={"mother_pools":{}}
    for name,mask in masks.items():
        df=donor_table(mask); pdv=df[df.diagnosis=="PD"]; ctv=df[df.diagnosis=="CTRL"]
        out["mother_pools"][name]={"n_nuclei":int(mask.sum()),"n_donors":int(len(df)),"donors_PD_CTRL":[int(len(pdv)),int(len(ctv))],
                                   "strict_pass_pct":100*float(mask.mean()),"groups_n":{"PD":int((mask&(diag=="PD")).sum()),"CTRL":int((mask&(diag=="CTRL")).sum())},
                                   "Delta":welch(pdv.d,ctv.d),"total_disagreement_mean_pct":float(df.total_disagreement_pct.mean()) if "total_disagreement_pct" in df else None}
        df["total_disagreement_pct"]=100*(df.G2+df.G3)/df.N
        out["mother_pools"][name]["total_disagreement_mean_pct"]=float(df.total_disagreement_pct.mean())
    # Composition standardization on wide donor table.
    df=donor_table(masks["wide_author_neurons"])
    df["q"]=df.A_pos/df.N; df["u"]=df.G3/(df.N-df.A_pos); df["v"]=df.G2/df.A_pos
    valid=(df.A_pos>0)&(df.A_pos<df.N)
    comp=df[valid].copy().reset_index(drop=True)
    qcommon=(comp.loc[comp.diagnosis=="PD","q"].mean()+comp.loc[comp.diagnosis=="CTRL","q"].mean())/2
    comp["d_raw_pp"]=comp.d
    comp["d_std_Aanchor_pp"]=100*((1-qcommon)*comp.u-qcommon*comp.v)
    # B anchor: reverse from B-positive qB; net A-B then sign reversed.
    comp["qB"]=comp.B_pos/comp.N; comp["u_rev"]=comp.G2/(comp.N-comp.B_pos); comp["v_rev"]=comp.G3/comp.B_pos
    qcommon_rev=(comp.loc[comp.diagnosis=="PD","qB"].mean()+comp.loc[comp.diagnosis=="CTRL","qB"].mean())/2
    comp["d_std_Banchor_reoriented_pp"]= -100*((1-qcommon_rev)*comp.u_rev-qcommon_rev*comp.v_rev)
    raw_sub=welch(comp.loc[comp.diagnosis=="PD","d_raw_pp"],comp.loc[comp.diagnosis=="CTRL","d_raw_pp"])
    std=welch(comp.loc[comp.diagnosis=="PD","d_std_Aanchor_pp"],comp.loc[comp.diagnosis=="CTRL","d_std_Aanchor_pp"])
    rev=welch(comp.loc[comp.diagnosis=="PD","d_std_Banchor_reoriented_pp"],comp.loc[comp.diagnosis=="CTRL","d_std_Banchor_reoriented_pp"])
    # Paired donor bootstrap recomputing common q in every draw.
    pdidx=np.flatnonzero(comp.diagnosis.to_numpy()=="PD"); ctidx=np.flatnonzero(comp.diagnosis.to_numpy()=="CTRL")
    boots={"raw_subset":[],"standardized_Aanchor":[],"standardized_Banchor_reoriented":[]}
    q=comp.q.to_numpy(); u=comp.u.to_numpy(); v=comp.v.to_numpy(); qB=comp.qB.to_numpy(); ur=comp.u_rev.to_numpy(); vr=comp.v_rev.to_numpy()
    for k in range(5000):
        pi=rng.choice(pdidx,len(pdidx),replace=True); ci=rng.choice(ctidx,len(ctidx),replace=True)
        # Explicit recomputation for each group's resampled donors.
        qc_a=(q[pi].mean()+q[ci].mean())/2
        da=100*((1-qc_a)*u[pi]-qc_a*v[pi]); db=100*((1-qc_a)*u[ci]-qc_a*v[ci])
        boots["standardized_Aanchor"].append(float(da.mean()-db.mean()))
        qc_b=(qB[pi].mean()+qB[ci].mean())/2
        da_b=-100*((1-qc_b)*ur[pi]-qc_b*vr[pi]); db_b=-100*((1-qc_b)*ur[ci]-qc_b*vr[ci])
        boots["standardized_Banchor_reoriented"].append(float(da_b.mean()-db_b.mean()))
        boots["raw_subset"].append(float(comp.d_raw_pp.to_numpy()[pi].mean()-comp.d_raw_pp.to_numpy()[ci].mean()))
    for key,vv in boots.items():
        arr=np.asarray(vv); arr_stats=np.quantile(arr,[.025,.975]).tolist()
        if key=="raw_subset": raw_sub["bootstrap_CI95"]=arr_stats
        elif key=="standardized_Aanchor": std["bootstrap_CI95"]=arr_stats
        else: rev["bootstrap_CI95"]=arr_stats
    out["composition"]={"valid_donors":int(len(comp)),"valid_PD_CTRL":[int((comp.diagnosis=="PD").sum()),int((comp.diagnosis=="CTRL").sum())],
                        "excluded_zero_or_full_A":[str(x) for x in df.loc[~valid,"donor"]],
                        "common_q_Aanchor":float(qcommon),"common_qB_anchor":float(qcommon_rev),
                        "raw_same_subset":raw_sub,"standardized_Aanchor":std,"standardized_Banchor_reoriented":rev}
    comp.to_csv(os.path.join(RES,"composition_donor_table.csv"),index=False,encoding="utf-8-sig")
    with open(os.path.join(RES,"motherpool_composition_results.json"),"w",encoding="utf-8") as fh: json.dump(out,fh,ensure_ascii=False,indent=2)
    print(json.dumps(out,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
