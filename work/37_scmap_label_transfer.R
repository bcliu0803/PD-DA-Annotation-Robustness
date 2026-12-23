#!/usr/bin/env Rscript

options(stringsAsFactors = FALSE)

suppressPackageStartupMessages({
  library(Matrix)
  library(SingleCellExperiment)
  library(scmap)
})

root_arg <- commandArgs(trailingOnly = FALSE)[grep("^--file=", commandArgs(trailingOnly = FALSE))]
root <- file.path(dirname(sub("^--file=", "", root_arg)), "..")
dir <- file.path(root, "work", "R_inputs")
outdir <- file.path(root, "work", "results")
labels.df <- read.csv(file.path(dir, "reference_labels.csv"), stringsAsFactors = FALSE)
reference_labels <- factor(labels.df$label, levels = c("nonDA", "DA"))

run_one <- function(config) {
  cat("scmap-cell", config, "start\n")
  t0 <- Sys.time()
  ref <- as(readMM(file.path(dir, paste0("reference_", config, "_genes_x_cells.mtx"))),
            "CsparseMatrix")
  query <- as(readMM(file.path(dir, paste0("discovery_", config, "_genes_x_cells.mtx"))),
              "CsparseMatrix")
  genes <- read.csv(
    file.path(dir, paste0("reference_", config, "_genes.csv")),
    stringsAsFactors = FALSE
  )$gene
  rownames(ref) <- genes
  rownames(query) <- genes
  colnames(ref) <- paste0("ref_", seq_len(ncol(ref)))
  colnames(query) <- paste0("query_", seq_len(ncol(query)))

  # scmap-cell operates on cosine-normalized features. The inputs are the
  # same within-nucleus relative-rank features used by the other comparators.
  ref_dense <- as.matrix(ref)
  ref_sce <- SingleCellExperiment(
    assays = list(logcounts = ref_dense),
    rowData = DataFrame(
      feature_symbol = genes,
      scmap_features = rep(TRUE, length(genes))
    )
  )
  set.seed(20261222)
  ref_sce <- indexCell(ref_sce, M = 50, k = 120)
  saveRDS(
    metadata(ref_sce)$scmap_cell_index,
    file.path(outdir, paste0("scmap_", config, "_index.rds"))
  )

  query_dense <- as.matrix(query)
  query_sce <- SingleCellExperiment(
    assays = list(logcounts = query_dense),
    rowData = DataFrame(
      feature_symbol = genes,
      scmap_features = rep(TRUE, length(genes))
    )
  )
  set.seed(20261222)
  result <- scmapCell(
    projection = query_sce,
    index_list = list(reference = metadata(ref_sce)$scmap_cell_index),
    w = 10
  )[[1]]
  cells <- result$cells
  similarities <- result$simil_matrix
  if (nrow(cells) != 10 && ncol(cells) == 10) {
    cells <- t(cells)
    similarities <- t(similarities)
  }
  stopifnot(nrow(cells) == 10, ncol(cells) == ncol(query))
  reference_index <- matrix(
    as.integer(reference_labels)[cells], nrow = 10, ncol = ncol(query)
  )
  # Unweighted top-10 neighbor voting avoids instability from negative or
  # differently scaled cosine similarities while retaining the standard
  # scmap-cell nearest-neighbor search.
  score_DA <- colMeans(reference_index == 2)
  predicted <- factor(score_DA > 0.5, levels = c(FALSE, TRUE),
                      labels = c("nonDA", "DA"))
  write.csv(
    data.frame(
      cell_index = seq_along(score_DA),
      score_DA = score_DA,
      label = predicted,
      nearest_reference_index = cells[1, ]
    ),
    file.path(outdir, paste0("scmap_", config, "_discovery.csv")),
    row.names = FALSE
  )
  cat(
    "scmap-cell", config, "done sec",
    as.numeric(difftime(Sys.time(), t0, units = "secs")), "\n"
  )
}

run_one("B")
run_one("A")
