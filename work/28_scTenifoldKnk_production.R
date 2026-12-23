#!/usr/bin/env Rscript

options(stringsAsFactors = FALSE)

suppressPackageStartupMessages({
  library(Matrix)
  library(scTenifoldKnk)
  library(scTenifoldNet)
})

root_arg <- commandArgs(trailingOnly = FALSE)[grep("^--file=", commandArgs(trailingOnly = FALSE))]
root <- file.path(dirname(sub("^--file=", "", root_arg)), "..")
in_dir <- file.path(root, "work", "data", "scTenifoldKnk", "control_DA")
out_dir <- file.path(root, "work", "results", "scTenifoldKnk")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
seed_value <- as.integer(Sys.getenv("KNNK_SEED", "1"))

genes <- readLines(file.path(in_dir, "genes.txt"), warn = FALSE)
con <- gzfile(file.path(in_dir, "counts_genes_by_cells.mtx.gz"), "rt")
x <- as(Matrix::readMM(con), "CsparseMatrix")
close(con)
stopifnot(nrow(x) == length(genes))
rownames(x) <- genes

if (anyDuplicated(genes)) {
  unique_genes <- unique(genes)
  xt <- as(x, "TsparseMatrix")
  x <- sparseMatrix(
    i = match(genes, unique_genes)[xt@i + 1],
    j = xt@j + 1,
    x = xt@x,
    dims = c(length(unique_genes), ncol(x)),
    dimnames = list(unique_genes, NULL)
  )
}

# Apply QC once so the complete set of retained TFs can be perturbed.
qc_counts <- scTenifoldKnk:::scQC(
  x,
  minLibSize = 1000,
  removeOutlierCells = TRUE,
  minPCT = 0.15,
  maxMTratio = 0.10
)
tfs <- unique(trimws(readLines(
  file.path(root, "work", "data", "tf_resources", "hs_hgnc_tfs.txt"),
  warn = FALSE
)))
network_tfs <- sort(intersect(rownames(qc_counts), tfs))
memory <- scTenifoldNet::checkMemory(
  nGenes = nrow(qc_counts), nNet = 10, nConditions = 1, warn = FALSE
)

started <- proc.time()
fit <- scTenifoldKnk(
  countMatrix = qc_counts,
  gKO = network_tfs,
  transcriptomeWide = TRUE,
  qc = FALSE,
  nc_lambda = 0,
  nc_nNet = 10,
  nc_nCells = 500,
  nc_nComp = 3,
  nc_scaleScores = TRUE,
  nc_symmetric = FALSE,
  nc_q = 0.9,
  td_K = 3,
  td_maxIter = 1000,
  td_maxError = 1e-5,
  td_nDecimal = 3,
  ma_nDim = 2,
  ma_method = "heat",
  ma_heatT = 10,
  dr_direction = TRUE,
  dr_directionT = 5,
  dr_directionRegressLibSize = TRUE,
  nCores = 4,
  seed = seed_value
)
elapsed <- (proc.time() - started)[["elapsed"]]

saveRDS(
  fit, file.path(
    out_dir, sprintf("production_minPCT15_TFs_seed%d.rds", seed_value)
  ),
  compress = "xz"
)
writeLines(
  network_tfs,
  file.path(out_dir, sprintf("production_minPCT15_TFs_seed%d.txt", seed_value))
)
summary_lines <- c(
  sprintf("scTenifoldKnk version: %s", as.character(packageVersion("scTenifoldKnk"))),
  sprintf("QC network input: %d genes by %d control DA nuclei",
          nrow(qc_counts), ncol(qc_counts)),
  sprintf("Estimated peak memory before run: %.2f GB; reported available: %.2f GB",
          memory$required / 1e9, memory$available / 1e9),
  sprintf("Perturbed TFs: %d", length(network_tfs)),
  sprintf("WT network dimension: %d genes", nrow(fit$tensorNetworks$WT)),
  sprintf("Perturbation distance matrix: %s",
          paste(dim(fit$perturbationDistances), collapse = " by ")),
  sprintf("Perturbation direction matrix: %s",
          paste(dim(fit$perturbationDirections), collapse = " by ")),
  sprintf("Elapsed seconds: %.1f", elapsed),
  sprintf(
    "Parameters: nNet=10; nCells=500; nComp=3; q=0.9; tensor K=3; heatT=10; directionT=5; directionRegressLibSize=TRUE; seed=%d",
    seed_value
  )
)
writeLines(
  summary_lines,
  file.path(out_dir, sprintf("production_summary_seed%d.txt", seed_value))
)
cat(paste(summary_lines, collapse = "\n"), "\n")
