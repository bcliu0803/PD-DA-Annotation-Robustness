suppressPackageStartupMessages({
  
  library(Matrix)
  library(Seurat)
})
options(future.globals.maxSize=8*1024^3)
root <- "work"; dir <- file.path(root,"R_inputs"); outdir <- file.path(root,"results")
labels.df <- read.csv(file.path(dir,"reference_labels.csv"),stringsAsFactors=FALSE)
run_one <- function(config) {
  cat("Seurat",config,"start\n"); flush.console(); t0 <- Sys.time()
  ref <- readMM(file.path(dir,paste0("reference_",config,"_genes_x_cells.mtx")))
  query <- readMM(file.path(dir,paste0("discovery_",config,"_genes_x_cells.mtx")))
  genes <- read.csv(file.path(dir,paste0("reference_",config,"_genes.csv")),stringsAsFactors=FALSE)$gene
  ref <- as(ref,"CsparseMatrix"); query <- as(query,"CsparseMatrix")
  rownames(ref)<-genes; rownames(query)<-genes
  colnames(ref)<-paste0("ref_",seq_len(ncol(ref))); colnames(query)<-paste0("query_",seq_len(ncol(query)))
  refobj <- CreateSeuratObject(counts=ref,meta.data=data.frame(label=labels.df$label,row.names=colnames(ref)),project="ref",min.cells=0,min.features=0)
  refobj <- NormalizeData(refobj,verbose=FALSE)
  VariableFeatures(refobj) <- genes
  refobj <- ScaleData(refobj,features=genes,verbose=FALSE)
  refobj <- RunPCA(refobj,features=genes,npcs=30,verbose=FALSE)
  qobj <- CreateSeuratObject(counts=query,project="query",min.cells=0,min.features=0)
  qobj <- NormalizeData(qobj,verbose=FALSE)
  cat("objects",config,"dim",dim(refobj),dim(qobj),"elapsed",as.numeric(difftime(Sys.time(),t0,units="secs")),"\n"); flush.console()
  anchors <- FindTransferAnchors(reference=refobj,query=qobj,features=genes,dims=1:30,
                                 reference.reduction="pca",normalization.method="LogNormalize",
                                 k.anchor=5,verbose=FALSE)
  pred <- TransferData(anchorset=anchors,refdata=refobj$label,dims=1:30,verbose=FALSE)
  write.csv(data.frame(cell_index=seq_len(nrow(pred)),predicted.id=pred$predicted.id,
                       prediction.score.DA=pred$prediction.score.DA,
                       prediction.score.nonDA=pred$prediction.score.nonDA),
            file.path(outdir,paste0("seurat_",config,"_discovery.csv")),row.names=FALSE)
  cat("Seurat",config,"done sec",as.numeric(difftime(Sys.time(),t0,units="secs")),"\n"); flush.console()
  rm(ref,query,refobj,qobj,anchors,pred); gc()
}
requested <- commandArgs(trailingOnly = TRUE)
configs <- if (length(requested)) requested else c("B", "A")
for (config in configs) run_one(config)
