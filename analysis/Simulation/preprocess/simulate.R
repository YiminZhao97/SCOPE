# Generate the four-segment simulation for Fig. 2 using base R.
args <- commandArgs(trailingOnly = TRUE)
if (length(args)) {
  out <- args[1]
} else {
  script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1])
  # Rscript may encode spaces in --file when the checkout path contains spaces.
  if (!file.exists(script)) script <- gsub("~+~", " ", script, fixed = TRUE)
  out <- file.path(dirname(dirname(normalizePath(script, mustWork = TRUE))), "generated")
}
dir.create(out, recursive = TRUE, showWarnings = FALSE)

# Each row contains the end point followed by the start point.
cell_segments <- rbind(c(-20, 10, 25, 100), c(60, 80, 25, 100),
                       c(40, 10, 60, 80), c(60, 80, 100, 25))
gene_segments <- rbind(c(20, 90, 25, 100), c(90, 20, 100, 25)) / 20

sample_segments <- function(segments, n) {
  do.call(rbind, lapply(seq_len(nrow(segments)), function(i) {
    pos <- runif(n)
    x <- pos * segments[i, 1] + (1 - pos) * segments[i, 3] + rnorm(n, sd = 5)
    y <- pos * segments[i, 2] + (1 - pos) * segments[i, 4] + rnorm(n, sd = 5)
    cbind(x, y, pos)
  }))
}

set.seed(10)
cells <- sample_segments(cell_segments, 200)
genes <- sample_segments(gene_segments, 120)
mat <- cells[, 1:2] %*% t(genes[, 1:2]) / 250

# Preserve the scaling used in the saved Fig. 2 data. Column j was centered
# by its own mean and divided by the standard deviation of row j.
row_sd <- apply(mat, 1, sd)
mat <- sweep(mat, 2, colMeans(mat), "-")
mat <- sweep(mat, 2, row_sd[seq_len(ncol(mat))], "/")
rownames(mat) <- paste0("cell", seq_len(nrow(mat)))
colnames(mat) <- paste0("gene", seq_len(ncol(mat)))

pos <- matrix(cells[, "pos"], nrow = 200)
pseudotime <- c(pos[, 1], pos[, 2] / 2, 0.5 + pos[, 3] / 2, 1 - pos[, 4] / 2)
write.csv(mat, file.path(out, "sim.csv"))
write.csv(data.frame(pseudotime), file.path(out, "sim_pseudotime.csv"),
          row.names = FALSE)
