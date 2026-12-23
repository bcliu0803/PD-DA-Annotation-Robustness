#!/usr/bin/env Rscript

options(stringsAsFactors = FALSE)

suppressPackageStartupMessages({
  library(Matrix)
  library(randomForest)
})

root_arg <- commandArgs(trailingOnly = FALSE)[grep("^--file=", commandArgs(trailingOnly = FALSE))]
root <- file.path(dirname(sub("^--file=", "", root_arg)), "..")
dir <- file.path(root, "work", "R_inputs")
outdir <- file.path(root, "work", "results")
labels.df <- read.csv(file.path(dir, "reference_labels.csv"), stringsAsFactors = FALSE)
y_all <- factor(labels.df$label, levels = c("nonDA", "DA"))
set.seed(20261222)
selected <- unlist(lapply(seq_len(8), function(donor) {
  lapply(levels(y_all), function(className) {
    idx <- which(labels.df$donor == donor & y_all == className)
    if (length(idx) > 500) sample(idx, 500) else idx
  })
}), use.names = FALSE)
selected <- sort(selected)

run_one <- function(config) {
  cat("randomForest", config, "start; training cells", length(selected), "\n")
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
  train_x <- t(as.matrix(ref[, selected, drop = FALSE]))
  colnames(train_x) <- genes
  query_x <- t(as.matrix(query))
  colnames(query_x) <- genes
  set.seed(20261222)
  fit <- randomForest(
    x = train_x,
    y = y_all[selected],
    ntree = 200,
    mtry = floor(sqrt(length(genes))),
    nodesize = 10,
    importance = FALSE,
    proximity = FALSE,
    do.trace = 50,
    keep.forest = TRUE
  )
  predicted <- predict(fit, query_x, type = "prob")
  classes <- predict(fit, query_x, type = "response")
  write.csv(
    data.frame(
      cell_index = seq_len(nrow(query_x)),
      score_DA = predicted[, "DA"],
      label = as.character(classes)
    ),
    file.path(outdir, paste0("randomforest_", config, "_discovery.csv")),
    row.names = FALSE
  )
  saveRDS(
    list(selected_reference_rows = selected, confusion = fit$confusion,
         oob_error = fit$err.rate[nrow(fit$err.rate), "OOB"]),
    file.path(outdir, paste0("randomforest_", config, "_fit_summary.rds"))
  )
  cat(
    "randomForest", config, "done sec",
    round(as.numeric(difftime(Sys.time(), t0, units = "secs")), 1), "\n"
  )
  rm(ref, query, train_x, query_x, fit)
  gc()
}

run_one("B")
run_one("A")
