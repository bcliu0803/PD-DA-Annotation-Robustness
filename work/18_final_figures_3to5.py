#!/usr/bin/env python3
"""Generate the remaining final-layout figures 3-5."""
import json, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_hex

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "work", "results"); FIG = os.path.join(RES, "figures")
NAVY, BLUE, RED, GREEN, GRAY, ORANGE = "#1F4E79", "#2F75B5", "#C0392B", "#2E7D32", "#7F8C8D", "#D68910"

def style(ax, ygrid=True):
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    if ygrid: ax.grid(axis="y", alpha=.18)

def panel_label(ax, label, title):
    ax.set_title(f"{label}  {title}", loc="left", fontweight="bold", fontsize=11)

# ---------------- Figure 3: mechanisms / identity boundary ----------------
panel = json.load(open(os.path.join(RES,"discovery_panel_by_group.json"),encoding="utf-8"))
rob = json.load(open(os.path.join(RES,"pcfinal_discovery_robustness.json"),encoding="utf-8"))
rand = json.load(open(os.path.join(RES,"random_gene_score_control.json"),encoding="utf-8"))
pg = pd.DataFrame(panel["groups"]); order=["G1_both_DA","G2_A_only","G3_B_only","G4_neither"]; pg=pg.set_index("group").loc[order].reset_index()
labels=["G1\nboth DA","G2\nA only","G3\nB only","G4\nneither"]
colors=[NAVY,RED,BLUE,GREEN]
fig,axes=plt.subplots(2,2,figsize=(11.2,7.3))
# A counts log
ax=axes[0,0]; counts=pg.n.to_numpy(); bars=ax.bar(labels,counts,color=colors,width=.65); ax.set_yscale("log"); ax.set_ylabel("Nuclei (log scale)"); panel_label(ax,"A","Final A/B label transitions");
for b,v in zip(bars,counts): ax.text(b.get_x()+b.get_width()/2,v*1.10,f"{int(v):,}\n({100*v/counts.sum():.1f}%)",ha="center",va="bottom",fontsize=8.5)
ax.set_ylim(10,15000); style(ax)
# B quality normalized to G1
ax=axes[0,1]; x=np.arange(4); w=.36
nc=100*pg.nCount_median/pg.nCount_median.iloc[0]; nf=100*pg.nFeature_median/pg.nFeature_median.iloc[0]
ax.bar(x-w/2,nc,w,color=ORANGE,label="nCount / G1"); ax.bar(x+w/2,nf,w,color=NAVY,label="nFeature / G1")
ax.axhline(100,color=GRAY,ls=":",lw=1); ax.set_xticks(x,labels); ax.set_ylabel("Median depth relative to G1 (%)"); ax.set_ylim(0,190); ax.legend(frameon=False,fontsize=8,loc="upper left"); panel_label(ax,"B","Lower depth in changed nuclei"); style(ax)
# C panel scores
ax=axes[1,0]; w=.25
for k,(key,lab,col) in enumerate([("reserved_score_mean","Reserved identity",NAVY),("neural_score_mean","Neuronal markers",BLUE),("glial_score_mean","Glial/ambient",GRAY)]):
    ax.bar(x+(k-1)*w,pg[key],w,color=col,label=lab)
ax.set_xticks(x,labels); ax.set_ylabel("Mean detected genes (0–5 or 0–6 panel)"); ax.legend(frameon=False,fontsize=8,ncol=3,loc="upper right"); ax.set_ylim(0,3.05); panel_label(ax,"C","Reserved identity / lineage panels"); style(ax)
# D random control
ax=axes[1,1]; q=rand["random_matched_four_gene"]; d=rand["direct_target_removal"]
names=["Random\nmedian","Random\nmaximum","Targets\ndirect"]
vals=[q["flips_min_median_max"][1],q["flips_min_median_max"][2],d["flips"]]
b=ax.bar(names,vals,color=[GRAY,GRAY,RED],width=.62); ax.set_yscale("log"); ax.set_ylabel("Label flips (log scale)")
for bb,v in zip(b,vals): ax.text(bb.get_x()+bb.get_width()/2,v*1.12,f"{int(v)}",ha="center",fontsize=9)
ax.text(.03,.96,f"|Δ|: random median {q['abs_Delta_median_max_pp'][0]:.3f} pp, max {q['abs_Delta_median_max_pp'][1]:.3f} pp\ntarget direct {abs(d['Delta_direct_removal_minus_full_pp']):.3f} pp",transform=ax.transAxes,fontsize=8,va="top",bbox=dict(facecolor="white",edgecolor="#C9D3DA",boxstyle="round,pad=.3"))
ax.set_ylim(0.7,2000); panel_label(ax,"D","Direct removal vs matched random sets"); style(ax)
fig.tight_layout(); fig.savefig(os.path.join(FIG,"FigPC3_mechanism.png"),dpi=220); plt.close(fig)

# ---------------- Figure 4: model robustness / sensitivity ----------------
alpha=json.load(open(os.path.join(RES,"alt_a1e-4_discovery_primary_results.json"),encoding="utf-8"))
agrid=[
 ("Coverage α=1e−4",alpha),
 ("Coverage α=1e−3",json.load(open(os.path.join(RES,"alt_a1e-3_discovery_primary_results.json"),encoding="utf-8"))),
 ("PC converged α=1e−4",json.load(open(os.path.join(RES,"pcfinal_discovery_primary_results.json"),encoding="utf-8"))),
]
fig,axes=plt.subplots(2,2,figsize=(11.2,7.3))
# A alpha forest
ax=axes[0,0]; ys=np.arange(len(agrid))[::-1]
for y,(lab,j) in zip(ys,agrid):
    d=j["methods"]["primary_logit_0"]["d_change_primary_Delta_pp"]; est=d["difference_PD_minus_CTRL"]; ci=d.get("CI95_normal_t"); col=RED if lab.startswith("PC") else NAVY
    ax.errorbar(est,y,xerr=[[est-ci[0]],[ci[1]-est]],fmt="o",color=col,capsize=4,lw=1.8,ms=6)
ax.axvline(0,color=GRAY,ls=":"); ax.axvspan(-2,2,color="#E8F5E9",zorder=0); ax.set_yticks(ys,[x[0] for x in agrid]); ax.set_xlabel("Δ (percentage points)"); ax.set_xlim(-2.7,2.9); panel_label(ax,"A","Regularization / feature space"); style(ax)
# B threshold curve final
curve=pd.read_csv(os.path.join(RES,"pcfinal_discovery_threshold_curve.csv")); ax=axes[0,1]
ax.plot(curve.probability_threshold,curve.Delta_pp,"-o",color=RED,lw=1.8,ms=5); ax.axhline(0,color=GRAY,ls=":"); ax.axhspan(-2,2,color="#E8F5E9",zorder=0); ax.set_xlabel("Nominal probability threshold"); ax.set_ylabel("Δ (percentage points)"); ax.set_ylim(-2.5,2.5); ax.set_xticks(np.arange(.1,1,.1)); panel_label(ax,"B","Final PC model threshold curve"); style(ax)
# C sensitivity forest
ax=axes[1,0]; meth=json.load(open(os.path.join(RES,"pcfinal_discovery_primary_results.json"),encoding="utf-8"))["methods"]
specs=[("Primary logit ≥0",meth["primary_logit_0"]["d_change_primary_Delta_pp"]),
       ("Specificity 95%",meth["specificity_95_pooled"]["d_change_primary_Delta_pp"]),
       ("Specificity 99%",meth["specificity_99_pooled"]["d_change_primary_Delta_pp"]),
       ("N ≥ 50 donors",rob["N_ge_50_only"])]
yy=np.arange(len(specs))[::-1]
for y,(lab,d) in zip(yy,specs):
    est=d["difference_PD_minus_CTRL"] if "difference_PD_minus_CTRL" in d else d["Delta"]
    ci=d.get("CI95_normal_t",d.get("CI95")); ax.errorbar(est,y,xerr=[[est-ci[0]],[ci[1]-est]],fmt="o",color=NAVY,capsize=4,lw=1.8,ms=6)
ax.axvline(0,color=GRAY,ls=":"); ax.axvline(rob["exclude_s0147"]["Delta"],color=GREEN,ls="--",lw=1.3); ax.set_yticks(yy,[x[0] for x in specs]); ax.set_xlabel("Δ (percentage points)"); ax.set_ylim(-.5,3.55); ax.text(.02,.98,f"Green dashed: exclude s.0147 ({rob['exclude_s0147']['Delta']:+.3f} pp)",transform=ax.transAxes,ha="left",va="top",fontsize=7.5,color="black",bbox=dict(facecolor="white",edgecolor="none",alpha=.95,pad=1.5)); panel_label(ax,"C","Threshold / denominator sensitivity"); style(ax)
# D leave-one-donor-out
ax=axes[1,1]; loo=rob["leave_one_donor_out_Delta"]; items=sorted(loo.items(),key=lambda kv:kv[1]); donors=[k for k,v in items]; vals=np.array([v for k,v in items]); diagmap=dict(zip(np.load(os.path.join(RES,"discovery_neuron_design.npz"),allow_pickle=True)["donor_ids"].astype(str),np.load(os.path.join(RES,"discovery_neuron_design.npz"),allow_pickle=True)["diagnosis"].astype(str))); cols=[RED if diagmap[d]=="PD" else BLUE for d in donors]
ax.scatter(np.arange(len(vals)),vals,c=cols,s=32,zorder=3); ax.vlines(np.arange(len(vals)),0,vals,color=cols,lw=1,alpha=.6); ax.axhline(0,color=GRAY,ls=":"); ax.set_xlabel("Donors ordered by leave-one-out Δ"); ax.set_ylabel("Δ after excluding donor (pp)"); ax.set_xticks([]); ax.text(.02,.96,"red=PD, blue=control",transform=ax.transAxes,ha="left",va="top",fontsize=8,color="black"); panel_label(ax,"D","Leave-one-donor-out Δ (29 donors)"); style(ax)
fig.tight_layout(); fig.savefig(os.path.join(FIG,"FigPC4_robustness.png"),dpi=220); plt.close(fig)

# ---------------- Figure 5: external transfer + GSE157783 boundary ----------------
ext=pd.read_csv(os.path.join(RES,"pcfinal_external_donor_results_primary.csv")); je=json.load(open(os.path.join(RES,"pcfinal_external_results.json"),encoding="utf-8"))
jm=json.load(open(os.path.join(RES,"multiregion_results.json"),encoding="utf-8"))
bres=json.load(open(os.path.join(RES,"boundary_results.json"),encoding="utf-8"))
fig,axes=plt.subplots(2,2,figsize=(11.2,7.3))
# A external paired
ax=axes[0,0]
for _,r in ext.iterrows():
    c=BLUE if r.disease_group=="CTR" else RED if r.disease_group.startswith("PD_") else GRAY
    ax.plot([0,1],[r.pA_pct,r.pB_pct],"-o",color=c,alpha=.55,lw=1.2,ms=2.8)
ax.set_xticks([0,1],["A","B"]); ax.set_ylabel("Predicted DA-label proportion (%)"); ax.plot([],[],color=RED,label="PD"); ax.plot([],[],color=BLUE,label="Control"); ax.plot([],[],color=GRAY,label="ILBD"); ax.set_ylim(0,110); ax.set_yticks([0,20,40,60,80,100]); ax.legend(frameon=False,fontsize=8,loc="upper left",bbox_to_anchor=(0,1.0)); panel_label(ax,"A","GSE329625 Smart-seq: paired samples"); style(ax)
# B author-label agreement across independent platforms
ax=axes[0,1]; cr=je["author_label_crosscheck_all_groups"]; mr=jm["author_label_crosscheck"]
pts=[("Smart-seq A",100*cr["A"]["specificity_vs_author_GABA"],100*cr["A"]["sensitivity_vs_author_DaN"],RED,"^",(2,2)),
     ("Smart-seq B",100*cr["B"]["specificity_vs_author_GABA"],100*cr["B"]["sensitivity_vs_author_DaN"],RED,"o",(2,2)),
     ("Droplet boundary A/B",100*bres["DaN_vs_resolved_nonDA"]["A"]["resolved_nonDA_specificity"],100*bres["DaN_vs_resolved_nonDA"]["A"]["DaN_sensitivity"],GREEN,"o",(-24,6)),
     ("Multi-region A/B",100*((mr["A"]["GABA_SN_specificity"]+mr["B"]["GABA_SN_specificity"])/2),100*((mr["A"]["Dopaminergic_sensitivity"]+mr["B"]["Dopaminergic_sensitivity"])/2),ORANGE,"D",(-30,6))]
for lab,xp,yp,col,mk,off in pts:
    ax.scatter(xp,yp,s=65,color=col,marker=mk,edgecolor="white",zorder=3); ax.text(xp+off[0],yp+off[1],lab,fontsize=7.5,color="black")
ax.set_xlim(64,104); ax.set_ylim(0,92); ax.set_xlabel("Specificity vs author non-DA (%)"); ax.set_ylabel("Sensitivity vs author DA (%)"); panel_label(ax,"B","Author-label agreement"); style(ax)
# C GSE157783 boundary call rate
ax=axes[1,0]; bdf=pd.DataFrame(bres["by_ontology"]); order2=["DaNs","CADPS2+ neurons","Excitatory","Inhibitory","GABA"]; bdf=bdf.set_index("ontology").loc[order2].reset_index(); yy=np.arange(len(bdf))[::-1]
ax.barh(yy,bdf.B_positive_pct,color=[GREEN if x=="DaNs" else ORANGE if x.startswith("CADPS2") else NAVY for x in bdf.ontology]); ax.set_yticks(yy,[f"{r.ontology} (n={int(r.n)})" for _,r in bdf.iterrows()]); ax.set_xlabel("Frozen-model DA call rate (%)"); ax.set_xlim(0,100)
for y,v in zip(yy,bdf.B_positive_pct): ax.text(v+1.2,y,f"{v:.1f}%",va="center",fontsize=8)
panel_label(ax,"C","GSE157783 droplet midbrain boundary"); style(ax, ygrid=False); ax.grid(axis="x",alpha=.18)
# D discovery/external/multi-region Delta forest
ax=axes[1,1]; jd=json.load(open(os.path.join(RES,"pcfinal_discovery_primary_results.json"),encoding="utf-8"))["methods"]["primary_logit_0"]["d_change_primary_Delta_pp"]; ex=je["PD_vs_CTRL"]["Delta_pp"]
md=jm["PD_vs_normal"]["Delta_pp"]
items=[("Discovery\nGSE243639",jd,NAVY),("External Smart-seq\nGSE329625",ex,RED),("Independent multi-region\n44,677 SN neurons",md,GREEN)]; yy=[2,1,0]
for y,(lab,d,col) in zip(yy,items):
    est=d.get("difference_PD_minus_CTRL",d.get("difference_PD_minus_normal")); ci=d.get("CI95_normal_t",d.get("CI95_t")); ax.errorbar(est,y,xerr=[[est-ci[0]],[ci[1]-est]],fmt="o",color=col,capsize=5,lw=2,ms=7)
ax.axvline(0,color=GRAY,ls=":"); ax.set_yticks(yy,[x[0] for x in items]); ax.set_xlabel("Δ (percentage points)"); panel_label(ax,"D","Is Δ transportable?"); style(ax, ygrid=False); ax.grid(axis="x",alpha=.18)
fig.tight_layout(); fig.savefig(os.path.join(FIG,"FigPC5_external_boundary.png"),dpi=220); plt.close(fig)
print("wrote final figures 3-5")
