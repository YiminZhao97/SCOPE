# Reproduce the FateID comparison on the supplied four-segment simulation.
if (!requireNamespace("FateID", quietly = TRUE)) stop("Install FateID as described in README.md.")
args <- commandArgs(trailingOnly = TRUE)
script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1])
if (!file.exists(script)) script <- gsub("~+~", " ", script, fixed = TRUE)
here <- dirname(normalizePath(script, mustWork = TRUE))
input <- if (length(args)) args[1] else file.path(here, "data", "simulation.csv.gz")
out <- if (length(args) > 1) args[2] else file.path(here, "results")
if (!file.exists(input)) stop("Missing simulation file: ", input)
sim <- read.csv(input, row.names = "cell_id", check.names = FALSE)
stopifnot(identical(rownames(sim), paste0("cell", 1:800)),
          identical(names(sim), c("pseudotime", paste0("gene", 1:240))),
          all(is.finite(as.matrix(sim))), all(sim$pseudotime >= 0 & sim$pseudotime <= 1))
x <- as.matrix(sim[, -1])
pcs <- prcomp(x)$x[, 1:2]
set.seed(17)
clusters <- kmeans(x, centers = 8)$cluster
targets <- c(1, 7, 8)
# The target IDs in this simulation correspond to the tips of segments 4, 3 and 1.
for (i in seq_along(targets)) {
  members <- which(clusters == targets[i])
  segments <- (members - 1) %/% 200 + 1
  if (!all(segments == c(4, 3, 1)[i])) stop("Check the target clusters for this input.")
}

# PC signs vary across BLAS implementations. Place cluster 1 at the upper right as in Fig. S5.
pcs <- sweep(pcs, 2, sign(colMeans(pcs[clusters == 1, ])), "*")
fb <- FateID::fateBias(t(x), clusters, targets, z = NULL, minnr = 5, minnrh = 10,
                       adapt = TRUE, confidence = 0.75, nbfactor = 5,
                       use.dist = FALSE, seed = 12345, nbtree = NULL)
stopifnot(!anyDuplicated(fb$trall), setequal(fb$trall, rownames(x)),
          setequal(rownames(fb$probs), rownames(x)))
# Keep the initial target cells gray. Scale only the subsequent recruitment sequence.
initial <- clusters %in% targets
recruited <- fb$trall[!fb$trall %in% rownames(x)[initial]]
rank <- match(rownames(x), recruited)
order01 <- (rank - 1) / (length(recruited) - 1)
probs <- fb$probs[rownames(x), paste0("t", targets)]
results <- data.frame(cell_id = rownames(x), pcs, cluster = clusters, initial = initial,
                      pseudotime = sim$pseudotime, recruitment_rank = rank,
                      recruitment_order = order01, probs, row.names = NULL)
dir.create(out, recursive = TRUE, showWarnings = FALSE)
write.csv(results, file.path(out, "fateid.csv"), row.names = FALSE, na = "")

draw <- function() {
  par(mfrow = c(2, 3), mar = c(3, 1, 3, 1), las = 1)
  panel <- function(title, colors, key, labels) {
    plot(pcs, type = "n", axes = FALSE, main = title, xlab = "", ylab = "")
    points(pcs, col = colors, pch = 16, cex = 0.72)
    legend("bottom", inset = -0.14, xpd = NA, horiz = TRUE, legend = labels,
           col = key, pch = 16, bty = "n", cex = 0.85)
  }
  gradient <- function(title, values, palette) {
    colors <- palette[1 + round(values * 100)]
    colors[is.na(values)] <- "grey75"
    panel(title, colors, palette[seq(1, 101, 25)], c("0", "0.25", "0.5", "0.75", "1"))
  }
  gradient("a   FateID recruitment order", order01, colorRampPalette(c("blue", "yellow", "red"))(101))
  gradient("b   Simulated pseudotime", sim$pseudotime, hcl.colors(101, "viridis"))
  key <- hcl(seq(15, 330, 45), c = 100, l = 65)
  panel("c   K-means clusters", key[clusters], key, 1:8)
  for (i in seq_along(targets)) {
    gradient(paste0(letters[3 + i], "   Fate bias for cluster ", targets[i]), probs[[i]],
             colorRampPalette(c("#2056BE", "white", "#D42121"))(101))
  }
}
pdf(file.path(out, "fateid.pdf"), width = 15, height = 8, useDingbats = FALSE)
draw()
invisible(dev.off())
png(file.path(out, "fateid.png"), width = 15, height = 8, units = "in", res = 180,
    type = if (capabilities("cairo")) "cairo" else getOption("bitmapType"))
draw()
invisible(dev.off())
message(sum(initial), " initial cells and ", length(recruited), " recruited cells. Results in ", out)
