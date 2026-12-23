#!/usr/bin/env python3
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG=os.path.join(ROOT,"work","results","figures")
fig,ax=plt.subplots(figsize=(11.2,5.7)); ax.set_xlim(0,100); ax.set_ylim(0,55); ax.axis("off")
def box(x,y,w,h,title,body,fc="#E8EEF4"):
    p=FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.25,rounding_size=1.2",linewidth=1.4,edgecolor="black",facecolor=fc)
    ax.add_patch(p); ax.text(x+w/2,y+h-2.2,title,ha="center",va="top",fontsize=10,fontweight="bold",color="black"); ax.text(x+w/2,y+h-5.0,body,ha="center",va="top",fontsize=8.4,color="black",linespacing=1.35)
def arrow(x1,y1,x2,y2):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",mutation_scale=13,linewidth=1.4,color="black"))
box(2,31,27,18,"Reference | GSE178265","8 neurotypical controls\n62,544 neuronal nuclei\nDonor-balanced LOSO\nProtein-coding rank model","#DCE6F1")
box(2,5,27,18,"Paired ablation A vs B","A: background + TH/SLC6A3/DDC/SLC18A2\nB: background only, retrained\nCommon nuclei and denominator","#E2F0D9")
box(36,31,27,18,"Discovery | GSE243639","15 PD and 14 controls\n6,196 high-level neurons\nDonor-level pA, pB and d\nPrimary effect Δ = difference-in-differences","#DCE6F1")
box(36,5,27,18,"Mechanistic audits","G1–G4 label transitions\nDepth and reserved identity panels\n1,000 random score removals\n100 random four-gene retrainings","#FFF2CC")
box(70,31,27,18,"Independent validation","GSE329625 Smart-seq: 7 controls/9 PD\nGSE157783: DaNs and CADPS2+ boundary\nMulti-region SN: 21 controls/80 PD\n44,677 neuronal nuclei","#E2F0D9")
box(70,5,27,18,"Robustness and inference","Alpha and threshold sensitivity\nWide/strict neuron mother pools\nUMI thinning and composition\nSingleR and Seurat comparisons","#FCE4D6")
arrow(29,40,36,40); arrow(15.5,31,15.5,23); arrow(29,14,36,14); arrow(63,40,70,40); arrow(63,14,70,14); arrow(50,31,50,23); arrow(83.5,31,83.5,23)
ax.text(50,53,"Multi-cohort paired-ablation study design",ha="center",va="top",fontsize=13,fontweight="bold",color="black")
fig.tight_layout(); fig.savefig(os.path.join(FIG,"FigPC0_workflow.png"),dpi=220,facecolor="white"); print("wrote workflow")
