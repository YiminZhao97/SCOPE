# Use the zero-based iteration index stored by SCOPE.
suppressPackageStartupMessages(library(Iso))
args <- commandArgs(trailingOnly = TRUE)
traj <- read.csv(args[1], stringsAsFactors = FALSE)
groups <- split(traj, list(traj$modality, traj$tf), drop = TRUE)
fits <- lapply(groups, function(g) {
  g <- g[order(g$iteration), ]
  m <- max(g$value)
  g$mode <- NA_real_
  g$fitted <- NA_real_
  if (is.finite(m) && m > 0) {
    fit <- Iso::ufit(y = g$value / m, x = g$iteration, type = "raw")
    g$mode <- fit$mode
    g$fitted <- fit$y
  }
  g[c("modality", "tf", "iteration", "mode", "fitted")]
})
write.csv(do.call(rbind, fits), args[2], row.names = FALSE)
