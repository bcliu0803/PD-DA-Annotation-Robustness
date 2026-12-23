#!/usr/bin/env Rscript

options(stringsAsFactors = FALSE)

suppressPackageStartupMessages(library(Matrix))

root_arg <- commandArgs(trailingOnly = FALSE)[grep("^--file=", commandArgs(trailingOnly = FALSE))]
root <- file.path(dirname(sub("^--file=", "", root_arg)), "..")
out_dir <- file.path(root, "work", "results", "scTenifoldKnk")
seed_value <- as.integer(Sys.getenv("KNNK_SEED", "1"))
disease_path <- file.path(
  root, "work", "results", "donor_signature",
  "primary_PD_vs_control_age_sex_known_age.csv.gz"
)
disease <- read.csv(gzfile(disease_path, "rt"), check.names = FALSE)
rownames(disease) <- disease$gene

score_fit <- function(fit, permutations = 2000L, seed = 20261222L) {
  D <- fit$perturbationDistances
  S <- fit$perturbationDirections
  W <- fit$tensorNetworks$WT
  genes <- intersect(colnames(D), rownames(disease))
  stopifnot(length(genes) > 500)
  D <- D[, genes, drop = FALSE]
  S <- S[, genes, drop = FALSE]
  signed <- D * S
  S_numeric <- as.matrix(S)
  tf_columns <- match(rownames(S_numeric), genes)
  tstat <- disease[genes, "t"]
  tstat <- tstat - mean(tstat)
  signed_centered <- signed
  norms <- numeric(nrow(signed))
  for (i in seq_len(nrow(signed))) {
    target <- rownames(signed)[i]
    keep <- genes != target
    signed_centered[i, !keep] <- 0
    signed_centered[i, keep] <- signed[i, keep] - mean(signed[i, keep])
    norms[i] <- sqrt(sum(signed_centered[i, ]^2))
  }
  t_norm <- sqrt(sum(tstat^2))
  pearson <- as.numeric(signed_centered %*% tstat) / (norms * t_norm)
  names(pearson) <- rownames(signed)

  # Remove the response shared by most simulated knockouts. This is a
  # TF-specific sensitivity score, not a causal probability.
  unit_weighted <- signed_centered / norms
  residual_weighted <- unit_weighted - matrix(
    colMeans(unit_weighted), nrow(unit_weighted), ncol(unit_weighted),
    byrow = TRUE
  )
  residual_weighted_norm <- numeric(nrow(residual_weighted))
  for (i in seq_len(nrow(residual_weighted))) {
    keep <- genes != rownames(residual_weighted)[i]
    residual_weighted[i, !keep] <- 0
    residual_weighted[i, keep] <-
      residual_weighted[i, keep] - mean(residual_weighted[i, keep])
    residual_weighted_norm[i] <- sqrt(sum(residual_weighted[i, ]^2))
  }
  pearson_tf_specific <- as.numeric(residual_weighted %*% tstat) /
    (residual_weighted_norm * t_norm)
  names(pearson_tf_specific) <- rownames(signed)

  direction_residual <- S_numeric - matrix(
    colMeans(S_numeric), nrow(S_numeric), ncol(S_numeric), byrow = TRUE
  )
  direction_residual_norm <- numeric(nrow(direction_residual))
  for (i in seq_len(nrow(direction_residual))) {
    keep <- genes != rownames(direction_residual)[i]
    direction_residual[i, !keep] <- 0
    direction_residual[i, keep] <-
      direction_residual[i, keep] - mean(direction_residual[i, keep])
    direction_residual_norm[i] <- sqrt(sum(direction_residual[i, ]^2))
  }
  pearson_direction_tf_specific <-
    as.numeric(direction_residual %*% tstat) /
    (direction_residual_norm * t_norm)
  names(pearson_direction_tf_specific) <- rownames(signed)

  spearman <- vapply(seq_len(nrow(signed)), function(i) {
    keep <- genes != rownames(signed)[i]
    suppressWarnings(cor(
      signed[i, keep], disease[genes[keep], "t"], method = "spearman"
    ))
  }, numeric(1))
  names(spearman) <- rownames(signed)

  k <- ceiling(0.10 * length(genes))
  top_score <- function(tvec) {
    selected <- order(abs(tvec), decreasing = TRUE)[seq_len(k)]
    weights <- numeric(length(tvec))
    weights[selected] <- sign(tvec[selected])
    scores <- as.numeric(S_numeric %*% weights) / k
    selected_tf <- !is.na(tf_columns) & weights[tf_columns] != 0
    if (any(selected_tf)) {
      rows <- which(selected_tf)
      cols <- tf_columns[rows]
      scores[rows] <- (
        scores[rows] * k - S_numeric[cbind(rows, cols)] * weights[cols]
      ) / (k - 1)
    }
    names(scores) <- rownames(S)
    scores
  }
  observed_top <- top_score(tstat)

  set.seed(seed)
  null_pearson <- matrix(
    NA_real_, nrow = permutations, ncol = nrow(signed),
    dimnames = list(NULL, rownames(signed))
  )
  null_top <- matrix(
    NA_real_, nrow = permutations, ncol = nrow(signed),
    dimnames = list(NULL, rownames(signed))
  )
  for (b in seq_len(permutations)) {
    perm <- sample.int(length(tstat))
    tp <- tstat[perm]
    null_pearson[b, ] <- as.numeric(signed_centered %*% tp) /
      (norms * sqrt(sum(tp^2)))
    null_top[b, ] <- top_score(tp)
  }
  p_pearson <- (1 + colSums(abs(null_pearson) >=
                              matrix(abs(pearson), permutations,
                                     nrow(signed), byrow = TRUE))) /
    (permutations + 1)
  p_top <- (1 + colSums(null_top >=
                         matrix(observed_top, permutations,
                                nrow(signed), byrow = TRUE))) /
    (permutations + 1)
  p_pearson_neg <- (1 + colSums(null_pearson <=
                                 matrix(pearson, permutations,
                                        nrow(signed), byrow = TRUE))) /
    (permutations + 1)
  data.frame(
    TF = rownames(signed),
    pearson_signed_vs_PD_t = pearson,
    spearman_signed_vs_PD_t = spearman,
    pearson_TF_specific_signed_vs_PD_t = pearson_tf_specific,
    pearson_TF_specific_direction_vs_PD_t = pearson_direction_tf_specific,
    PD_top10pct_direction_concordance = observed_top,
    empirical_p_two_sided = p_pearson,
    empirical_p_positive_mimic = p_pearson_neg,
    empirical_p_top10pct = p_top,
    FDR_two_sided = p.adjust(p_pearson, method = "BH"),
    FDR_positive_mimic = p.adjust(p_pearson_neg, method = "BH"),
    FDR_top10pct = p.adjust(p_top, method = "BH"),
    median_virtual_perturbation_distance = apply(D, 1, median),
    p95_virtual_perturbation_distance = apply(D, 1, quantile, 0.95),
    network_outdegree = Matrix::rowSums(W != 0)[rownames(signed)],
    disease_log2FC = disease[rownames(signed), "logFC"],
    disease_t = disease[rownames(signed), "t"],
    disease_P = disease[rownames(signed), "P.Value"],
    disease_FDR = disease[rownames(signed), "adj.P.Val"],
    row.names = NULL
  )
}

production <- readRDS(file.path(
  out_dir, sprintf("production_minPCT15_TFs_seed%d.rds", seed_value)
))
primary <- score_fit(production, permutations = 2000L, seed = 20261222L)
primary <- primary[order(-primary$pearson_signed_vs_PD_t), ]
write.csv(
  primary, file.path(
    out_dir, sprintf("production_TF_virtual_KO_scores_seed%d.csv", seed_value)
  ),
  row.names = FALSE, quote = TRUE
)

pilot <- readRDS(file.path(out_dir, "pilot_25pct_TFs_seed1.rds"))
pilot_scored <- score_fit(pilot, permutations = 200L, seed = 20261222L)
shared <- intersect(pilot_scored$TF, primary$TF)
pilot_compare <- data.frame(
  TF = shared,
  pilot_pearson = pilot_scored$pearson_signed_vs_PD_t[
    match(shared, pilot_scored$TF)
  ],
  production_pearson = primary$pearson_signed_vs_PD_t[
    match(shared, primary$TF)
  ],
  pilot_TF_specific_weighted =
    pilot_scored$pearson_TF_specific_signed_vs_PD_t[
      match(shared, pilot_scored$TF)
    ],
  production_TF_specific_weighted =
    primary$pearson_TF_specific_signed_vs_PD_t[
      match(shared, primary$TF)
    ],
  pilot_TF_specific_direction =
    pilot_scored$pearson_TF_specific_direction_vs_PD_t[
      match(shared, pilot_scored$TF)
    ],
  production_TF_specific_direction =
    primary$pearson_TF_specific_direction_vs_PD_t[
      match(shared, primary$TF)
    ],
  pilot_direction_concordance =
    pilot_scored$PD_top10pct_direction_concordance[
      match(shared, pilot_scored$TF)
    ],
  production_direction_concordance =
    primary$PD_top10pct_direction_concordance[
      match(shared, primary$TF)
    ]
)
write.csv(
  pilot_compare, file.path(
    out_dir, sprintf("pilot_vs_production_TF_scores_seed%d.csv", seed_value)
  ),
  row.names = FALSE
)
summary_lines <- c(
  sprintf("Production TFs scored: %d", nrow(primary)),
  sprintf("Network genes overlapping primary disease model: %d",
          length(intersect(colnames(production$perturbationDistances),
                           disease$gene))),
  sprintf("Empirical permutations: 2000"),
  sprintf("FDR<0.05 two-sided continuous signed-distance match: %d",
          sum(primary$FDR_two_sided < 0.05)),
  sprintf("FDR<0.05 positive PD-mimic: %d",
          sum(primary$FDR_positive_mimic < 0.05)),
  sprintf("FDR<0.05 top-decile direction match: %d",
          sum(primary$FDR_top10pct < 0.05)),
  sprintf("Pilot-production shared TFs: %d", length(shared)),
  sprintf("Pilot-production Pearson-score Spearman rho: %.3f",
          cor(pilot_compare$pilot_pearson,
              pilot_compare$production_pearson, method = "spearman")),
  sprintf("Pilot-production TF-specific weighted score Spearman rho: %.3f",
          cor(pilot_compare$pilot_TF_specific_weighted,
              pilot_compare$production_TF_specific_weighted,
              method = "spearman")),
  sprintf("Pilot-production TF-specific direction score Spearman rho: %.3f",
          cor(pilot_compare$pilot_TF_specific_direction,
              pilot_compare$production_TF_specific_direction,
              method = "spearman")),
  sprintf("Pilot-production direction-score Spearman rho: %.3f",
          cor(pilot_compare$pilot_direction_concordance,
              pilot_compare$production_direction_concordance,
              method = "spearman"))
)
writeLines(
  summary_lines,
  file.path(out_dir, sprintf("score_summary_seed%d.txt", seed_value))
)
cat(paste(summary_lines, collapse = "\n"), "\n")
