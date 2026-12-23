suppressPackageStartupMessages({
  
  library(Matrix)
  library(SingleR)
})
root <- "work"
dir <- file.path(root, "R_inputs")
outdir <- file.path(root, "results")
labels.df <- read.csv(file.path(dir, "reference_labels.csv"), stringsAsFactors=FALSE)
lab <- factor(labels.df$label, levels=c("nonDA","DA"))
run_one <- function(config) {
  cat("Reading", config, "matrices...\n"); flush.console()
  t0 <- Sys.time()
  ref <- readMM(file.path(dir, paste0("reference_", config, "_genes_x_cells.mtx")))
  test <- readMM(file.path(dir, paste0("discovery_", config, "_genes_x_cells.mtx")))
  genes <- read.csv(file.path(dir, paste0("reference_", config, "_genes.csv")), stringsAsFactors=FALSE)$gene
  rownames(ref) <- genes; rownames(test) <- genes
  cat("dim ref", dim(ref), "test", dim(test), "read sec", as.numeric(difftime(Sys.time(),t0,units="secs")), "\n"); flush.console()
  t1 <- Sys.time()
  pred <- SingleR(test=test, ref=ref, labels=lab, de.method="classic", de.n=500,
                  fine.tune=FALSE, prune=TRUE, num.threads=1)
  cat("SingleR", config, "sec", as.numeric(difftime(Sys.time(),t1,units="secs")), "\n"); flush.console()
  score_DA <- pred$scores[,"DA"]
  labels_out <- as.character(pred$labels)
  pruned <- as.character(pred$pruned.labels)
  write.csv(data.frame(cell_index=seq_along(score_DA), score_DA=score_DA,
                       label=labels_out, pruned_label=pruned),
            file.path(outdir, paste0("singler_", config, "_discovery.csv")), row.names=FALSE)
  rm(ref,test,pred); gc()
}
run_one("B")
run_one("A")
