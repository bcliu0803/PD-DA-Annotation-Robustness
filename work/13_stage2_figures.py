#!/usr/bin/env python3
import json, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "work", "results"); FIG = os.path.join(RES, "figures")
NAVY, BLUE, RED, GRAY = "#1F4E79", "#2F75B5", "#C0392B", "#7F8C8D"
def style(ax):
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False); ax.grid(axis="y", alpha=.18)

# PC reference OOF ROC
d=np.load(os.path.join(RES,"pc_reference_design.npz"),allow_pickle=True); y=d["labels"].astype(int)
scores={m:np.zeros(len(y),np.float32) for m in "AB"}
for h in range(8):
    z=np.load(os.path.join(ROOT,"work","models","pc_a1e-4_conv",f"oof_fold_{h}.npz"))
    for m in "AB": scores[m][z["rows"]]=z["score_"+m]
fig,ax=plt.subplots(figsize=(5.2,4.3))
for m,ls,c in [("A","-",NAVY),("B","--",RED)]:
    fpr,tpr,_=roc_curve(y,scores[m]); ax.plot(fpr,tpr,ls,color=c,lw=2,label=f"{m} AUROC={roc_auc_score(y,scores[m]):.4f}")
ax.plot([0,1],[0,1],":",color=GRAY); ax.set(xlabel="False positive rate",ylabel="True positive rate",title="Protein-coding reference LOSO ROC"); ax.legend(frameon=False); style(ax); fig.tight_layout(); fig.savefig(os.path.join(FIG,"FigPC1_reference_oof.png"),dpi=220); plt.close(fig)

# Discovery primary
df=pd.read_csv(os.path.join(RES,"pcfinal_discovery_donor_results_primary.csv")); j=json.load(open(os.path.join(RES,"pcfinal_discovery_primary_results.json"),encoding="utf-8"))["methods"]["primary_logit_0"]
fig,axes=plt.subplots(1,2,figsize=(10.2,4.2))
ax=axes[0]
for _,r in df.iterrows():
    c=RED if r.diagnosis=="PD" else BLUE; ax.plot([0,1],[r.pA_pct,r.pB_pct],"-o",color=c,alpha=.62,lw=1.4,ms=3.2)
ax.set_xticks([0,1],["A\nfour markers","B\nmarkers removed + retrained"]); ax.set_ylabel("Predicted DA-label proportion (%)"); ax.set_title("Platform-harmonized protein-coding model"); ax.plot([],[],color=RED,label="PD"); ax.plot([],[],color=BLUE,label="Control"); ax.legend(frameon=False,loc="upper center",bbox_to_anchor=(0.5,-0.22),ncol=2,borderaxespad=0,handlelength=2.0,columnspacing=2.5,fontsize=9); style(ax)
ax=axes[1]; rng=np.random.default_rng(3)
for i,(g,c) in enumerate([("PD",RED),("CTRL",BLUE)]):
    v=df.loc[df.diagnosis==g,"d_B_minus_A_pp"].to_numpy(); ax.scatter(i+rng.uniform(-.07,.07,len(v)),v,s=38,color=c,edgecolor="white",zorder=3); ax.hlines(v.mean(),i-.22,i+.22,color="black",lw=1.8)
ax.axhline(0,color=GRAY,ls=":"); ax.set_xticks([0,1],["PD","Control"]); ax.set_ylabel("d = pB − pA (percentage points)"); ax.set_title("Within-donor label shift"); ci=j["d_change_primary_Delta_pp"]["CI95_normal_t"]; ax.text(.02,.03,f"Δ = {j['d_change_primary_Delta_pp']['difference_PD_minus_CTRL']:+.2f} pp\n95% CI {ci[0]:+.2f} to {ci[1]:+.2f}",transform=ax.transAxes,bbox=dict(facecolor="white",edgecolor="#C9D3DA",boxstyle="round,pad=.35"),fontsize=9); style(ax)
fig.tight_layout(); fig.savefig(os.path.join(FIG,"FigPC2_discovery_primary.png"),dpi=220); plt.close(fig)

# External paired proportions + forest
ext=pd.read_csv(os.path.join(RES,"pcfinal_external_donor_results_primary.csv")); je=json.load(open(os.path.join(RES,"pcfinal_external_results.json"),encoding="utf-8"))
fig,axes=plt.subplots(1,2,figsize=(10.2,4.2),gridspec_kw={"width_ratios":[1.05,1]})
ax=axes[0]
for _,r in ext.iterrows():
    c=BLUE if r.disease_group=="CTR" else RED if r.disease_group.startswith("PD_") else GRAY; ax.plot([0,1],[r.pA_pct,r.pB_pct],"-o",color=c,alpha=.58,lw=1.3,ms=3)
ax.set_xticks([0,1],["A\nfour markers","B\nmarkers removed + retrained"]); ax.set_ylabel("Predicted DA-label proportion (%)"); ax.set_title("GSE329625: protein-coding model"); ax.plot([],[],color=RED,label="PD"); ax.plot([],[],color=BLUE,label="Control"); ax.plot([],[],color=GRAY,label="ILBD"); ax.legend(frameon=False,fontsize=8); style(ax)
ax=axes[1]
items=[("Discovery PC α=1e−4",j["d_change_primary_Delta_pp"],NAVY),("External PC α=1e−4",je["PD_vs_CTRL"]["Delta_pp"],RED)]
for yy,(lab,v,c) in zip([1,0],items):
    est=v["difference_PD_minus_CTRL"]; ci=v.get("CI95_t", v.get("CI95_normal_t")); ax.errorbar(est,yy,xerr=[[est-ci[0]],[ci[1]-est]],fmt="o",color=c,capsize=4,lw=1.8,ms=6)
ax.set_yticks([1,0],[x[0] for x in items]); ax.axvline(0,color=GRAY,ls=":"); ax.set_xlabel("Δ (percentage points)"); ax.set_title("Discovery vs external Δ"); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False); ax.grid(axis="x",alpha=.18)
fig.tight_layout(); fig.savefig(os.path.join(FIG,"FigPC3_external.png"),dpi=220); plt.close(fig)
print("wrote PC figures")
