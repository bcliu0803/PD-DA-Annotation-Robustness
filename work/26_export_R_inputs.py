#!/usr/bin/env python3
"""Export capped reference and discovery protein-coding rank matrices for the
optional R SingleR/Seurat label-transfer comparisons."""
import os
import numpy as np, pandas as pd
from scipy import sparse, io

ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES=os.path.join(ROOT,"work","results"); OUT=os.path.join(ROOT,"work","R_inputs"); os.makedirs(OUT,exist_ok=True)
CAP=2000; SEED=20261221

def write_mm(path, matrix):
    with open(path, "wb") as fh:
        io.mmwrite(fh, matrix)

def main():
    model=np.load(os.path.join(ROOT,"work","models","pc_a1e-4_conv","final_models.npz")); cols=model["cols"].astype(np.int32)
    pool=np.load(os.path.join(RES,"pc_pool_genes.npy"),allow_pickle=True).astype(str); genes=pool[cols]
    # Capped, donor-balanced reference rows identical to final training.
    ref=np.load(os.path.join(RES,"pc_reference_design.npz"),allow_pickle=True); Xr=sparse.csr_matrix((ref["X_data"],ref["X_indices"],ref["X_indptr"]),shape=tuple(int(x) for x in ref["X_shape"])); labels=ref["labels"].astype(np.int8); rawd=ref["donor_idx"].astype(np.int16); remap=np.full(256,-1,int)
    for new,old in enumerate([5,6,7,8,9,15,16,17]): remap[old]=new
    donor=remap[rawd]; rng=np.random.default_rng(SEED); chosen=[]
    for cls in (0,1):
        for d in range(8):
            idx=np.flatnonzero((labels==cls)&(donor==d))
            if len(idx)>CAP: idx=np.sort(rng.choice(idx,CAP,replace=False))
            chosen.append(idx)
    rows=np.concatenate(chosen); Xr=Xr[:,cols][rows]; tr=ref["target_percentiles"].astype(np.float32)[rows]; y=labels[rows]; dd=donor[rows]
    # MatrixMarket is genes x cells (transpose of AnnData/CSR).
    Aref=sparse.vstack([Xr.T,sparse.csr_matrix(tr.T)],format="csc"); write_mm(os.path.join(OUT,"reference_A_genes_x_cells.mtx"),Aref)
    write_mm(os.path.join(OUT,"reference_B_genes_x_cells.mtx"),Xr.T.tocsc())
    pd.DataFrame({"gene":list(genes)+["TH","SLC6A3","DDC","SLC18A2"]}).to_csv(os.path.join(OUT,"reference_A_genes.csv"),index=False)
    pd.DataFrame({"gene":genes}).to_csv(os.path.join(OUT,"reference_B_genes.csv"),index=False)
    pd.DataFrame({"label":np.where(y==1,"DA","nonDA"),"donor":dd}).to_csv(os.path.join(OUT,"reference_labels.csv"),index=False)
    print("reference exported",Aref.shape,flush=True)
    disc=np.load(os.path.join(RES,"pc_discovery_design.npz"),allow_pickle=True); Xd=sparse.csr_matrix((disc["X_data"],disc["X_indices"],disc["X_indptr"]),shape=tuple(int(x) for x in disc["X_shape"]))[:,cols]; td=disc["target_percentiles"].astype(np.float32)
    Adisc=sparse.vstack([Xd.T,sparse.csr_matrix(td.T)],format="csc"); write_mm(os.path.join(OUT,"discovery_A_genes_x_cells.mtx"),Adisc)
    write_mm(os.path.join(OUT,"discovery_B_genes_x_cells.mtx"),Xd.T.tocsc())
    pd.DataFrame({"cell_id":disc["cell_ids"].astype(str),"donor":disc["donor_ids"].astype(str),"author_sublabel":disc["author_sublabel"].astype(str)}).to_csv(os.path.join(OUT,"discovery_cells.csv"),index=False)
    print("discovery exported",Adisc.shape,flush=True)

if __name__=="__main__": main()
