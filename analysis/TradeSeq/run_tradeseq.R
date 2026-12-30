# Run all 20 fits, or select a dataset and seed to run one fit.
suppressPackageStartupMessages({
  library(tradeSeq)
  library(Matrix)
  library(BiocParallel)
})

args <- commandArgs(trailingOnly = TRUE)
script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
root <- if (length(args)) args[1] else file.path(dirname(normalizePath(script)), "results")
cores <- if (length(args) >= 2) as.integer(args[2]) else 1L
datasets <- c("setty", "persad")
seeds <- c(42L, 1:9)
if (length(args) > 4 || is.na(cores) || cores < 1L ||
    (length(args) >= 3 && !args[3] %in% datasets) ||
    (length(args) == 4 && !args[4] %in% seeds)) {
  stop("Usage: Rscript run_tradeseq.R [results_dir [cores [setty|persad [seed]]]]")
}
if (length(args) >= 3) datasets <- args[3]
if (length(args) == 4) seeds <- as.integer(args[4])

run_seed <- function(counts, pseudotime, weights, directory, seed, cores) {
  set.seed(seed)
  fit <- fitGAM(counts = counts, pseudotime = pseudotime, cellWeights = weights,
                nknots = 6, verbose = FALSE, parallel = TRUE, BPPARAM = MulticoreParam(cores))
  result <- patternTest(fit)
  stopifnot(identical(rownames(result), rownames(counts)))
  write.csv(result, file.path(directory, sprintf("pattern_test_seed_%d.csv", seed)))
  message(basename(directory), " seed ", seed, ": ", sum(!is.na(result$pvalue)), " tested genes")
}

for (dataset in datasets) {
  directory <- file.path(root, "tradeseq", dataset)
  counts <- as.matrix(readMM(file.path(directory, "counts.mtx")))
  cells <- read.csv(file.path(directory, "cells.csv"), row.names = 1, check.names = FALSE)
  rownames(counts) <- readLines(file.path(directory, "genes.txt"))
  colnames(counts) <- rownames(cells)
  pseudotime <- cbind(cells$pseudotime, cells$pseudotime)
  fates <- cells[, c("Ery", "Mono")]
  stopifnot(all(is.finite(pseudotime)), all(fates >= 0), all(rowSums(fates) > 0))
  weights <- as.matrix(fates / rowSums(fates))
  for (seed in seeds) run_seed(counts, pseudotime, weights, directory, seed, cores)
}
