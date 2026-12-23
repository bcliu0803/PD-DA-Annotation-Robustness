#!/usr/bin/env Rscript

options(stringsAsFactors = FALSE)

suppressPackageStartupMessages({
  library(edgeR)
  library(limma)
})

root <- file.path(dirname(commandArgs(trailingOnly = FALSE)[grep(
  "^--file=", commandArgs(trailingOnly = FALSE)
)] |> sub("^--file=", "", x = _)), "..")

data_path <- file.path(
  root, "work", "data", "pseudobulk", "multiregion_DA_donor_counts.tsv.gz"
)
meta_path <- file.path(
  root, "work", "data", "pseudobulk", "multiregion_DA_donor_metadata.csv"
)
tf_path <- file.path(root, "work", "data", "tf_resources", "hs_hgnc_tfs.txt")
out_dir <- file.path(root, "work", "results", "donor_signature")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

wide <- read.delim(
  gzfile(data_path, "rt"), check.names = FALSE, row.names = 1,
  stringsAsFactors = FALSE
)
counts <- t(as.matrix(wide))
storage.mode(counts) <- "double"
symbols <- sub("\\|.*$", "", rownames(counts))
rownames(counts) <- symbols
if (anyDuplicated(symbols)) {
  counts <- rowsum(counts, group = symbols, reorder = FALSE)
}

meta <- read.csv(meta_path, check.names = FALSE)
meta <- meta[match(colnames(counts), meta$donor_id), ]
stopifnot(identical(colnames(counts), meta$donor_id))
meta$disease <- factor(meta$disease, levels = c("normal", "Parkinson disease"),
                       labels = c("Control", "PD"))
meta$sex <- factor(meta$sex, levels = c("female", "male"),
                   labels = c("Female", "Male"))

run_model <- function(name, keep_donors, formula_text) {
  m <- meta[keep_donors, , drop = FALSE]
  y <- DGEList(counts = counts[, keep_donors, drop = FALSE])
  formula <- as.formula(formula_text)
  design <- model.matrix(formula, data = m)
  keep <- filterByExpr(y, design = design, min.count = 10)
  y <- y[keep, , keep.lib.sizes = FALSE]
  y <- calcNormFactors(y, method = "TMM")
  v <- voom(y, design = design, plot = FALSE)
  fit <- lmFit(v, design)
  fit <- eBayes(fit, robust = TRUE)
  stopifnot("diseasePD" %in% colnames(fit$coefficients))
  tab <- topTable(
    fit, coef = "diseasePD", number = Inf, sort.by = "P", confint = TRUE
  )
  tab$gene <- rownames(tab)
  tab$model <- name
  tab$n_donors <- nrow(m)
  tab$n_pd <- sum(m$disease == "PD")
  tab$n_control <- sum(m$disease == "Control")
  tab <- tab[, c(
    "model", "n_donors", "n_pd", "n_control", "gene", "logFC", "CI.L",
    "CI.R", "AveExpr", "t", "P.Value", "adj.P.Val", "B"
  )]
  tab <- tab[order(tab$P.Value), ]
  write.csv(tab, gzfile(file.path(out_dir, paste0(name, ".csv.gz"))),
            row.names = FALSE, quote = TRUE)
  list(table = tab, y = y, v = v, fit = fit, design = design, metadata = m)
}

known_age <- !is.na(meta$age)
primary <- run_model(
  "primary_PD_vs_control_age_sex_known_age",
  known_age, "~ disease + sex + age"
)
sensitivity_all <- run_model(
  "sensitivity_age_sex_sex_only_all101",
  rep(TRUE, nrow(meta)), "~ disease + sex"
)
sensitivity_n50 <- run_model(
  "sensitivity_age_sex_age_sex_min50_da",
  known_age & meta$n_da_nuclei >= 50, "~ disease + sex + age"
)

tfs <- unique(trimws(readLines(tf_path, warn = FALSE)))
tfs <- tfs[nzchar(tfs)]
tf_table <- primary$table[primary$table$gene %in% tfs, ]
write.csv(
  tf_table, gzfile(file.path(out_dir, "primary_TF_results.csv.gz")),
  row.names = FALSE, quote = TRUE
)

summarize_hits <- function(tab) {
  data.frame(
    fdr_0.05_abs_logfc_0.5 = sum(tab$adj.P.Val < 0.05 & abs(tab$logFC) >= 0.5),
    fdr_0.01_abs_logfc_0.5 = sum(tab$adj.P.Val < 0.01 & abs(tab$logFC) >= 0.5),
    up_fdr_0.05_logfc_0.5 = sum(
      tab$adj.P.Val < 0.05 & tab$logFC >= 0.5
    ),
    down_fdr_0.05_logfc_0.5 = sum(
      tab$adj.P.Val < 0.05 & tab$logFC <= -0.5
    )
  )
}

primary$table$signature_group <- "not_significant"
primary$table$signature_group[
  primary$table$adj.P.Val < 0.05 & primary$table$logFC >= 0.5
] <- "PD_up"
primary$table$signature_group[
  primary$table$adj.P.Val < 0.05 & primary$table$logFC <= -0.5
] <- "PD_down"
write.csv(
  primary$table, gzfile(file.path(out_dir, "primary_annotated_signature.csv.gz")),
  row.names = FALSE, quote = TRUE
)

pca <- prcomp(t(primary$v$E), center = TRUE, scale. = FALSE)
pca_df <- data.frame(
  donor_id = primary$metadata$donor_id,
  disease = primary$metadata$disease,
  sex = primary$metadata$sex,
  age = primary$metadata$age,
  n_da_nuclei = primary$metadata$n_da_nuclei,
  pca$x[, 1:10, drop = FALSE],
  check.names = FALSE
)
write.csv(pca_df, file.path(out_dir, "primary_PCA_donors.csv"), row.names = FALSE)
pca_assoc <- lapply(seq_len(10), function(i) {
  pc <- pca$x[, i]
  a <- summary(lm(pc ~ disease + sex + age, data = primary$metadata))
  coefs <- coef(a)
  r2 <- a$r.squared
  c(
    PC = i,
    variance_explained = pca$sdev[i]^2 / sum(pca$sdev^2),
    model_r2 = r2,
    disease_P = coefs["diseasePD", "Pr(>|t|)"],
    sex_P = coefs["sexMale", "Pr(>|t|)"],
    age_P = coefs["age", "Pr(>|t|)"]
  )
})
pca_assoc <- as.data.frame(do.call(rbind, pca_assoc))
write.csv(pca_assoc, file.path(out_dir, "primary_PCA_associations.csv"),
          row.names = FALSE)

summary_lines <- c(
  sprintf("Package versions: edgeR=%s; limma=%s",
          as.character(packageVersion("edgeR")),
          as.character(packageVersion("limma"))),
  sprintf("Input genes after duplicate-symbol aggregation: %d", nrow(counts)),
  sprintf("Primary retained genes: %d", nrow(primary$table)),
  sprintf("Primary donors: %d PD; %d control",
          sum(primary$metadata$disease == "PD"),
          sum(primary$metadata$disease == "Control")),
  sprintf("Primary all-gene hits: %s",
          paste(names(summarize_hits(primary$table)),
                unlist(summarize_hits(primary$table)), collapse = "; ")),
  sprintf("Primary TF hits: %s",
          paste(names(summarize_hits(tf_table)),
                unlist(summarize_hits(tf_table)), collapse = "; ")),
  sprintf("Sensitivity sex-only all101 all-gene hits: %s",
          paste(names(summarize_hits(sensitivity_all$table)),
                unlist(summarize_hits(sensitivity_all$table)), collapse = "; ")),
  sprintf("Sensitivity min50 all-gene hits: %s",
          paste(names(summarize_hits(sensitivity_n50$table)),
                unlist(summarize_hits(sensitivity_n50$table)), collapse = "; "))
)
writeLines(summary_lines, file.path(out_dir, "summary.txt"))
cat(paste(summary_lines, collapse = "\n"), "\n")
