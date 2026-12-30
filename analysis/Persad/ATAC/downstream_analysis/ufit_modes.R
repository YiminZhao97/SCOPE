# Fit each feature independently on the 1-based SCOPE recruitment iterations.
suppressMessages(library(Iso))
args <- commandArgs(trailingOnly = TRUE)
df <- read.csv(args[1], stringsAsFactors = FALSE)
fit_curve <- function(d) {
  d <- d[order(d$iteration), ]
  top <- max(d$importance)
  if (top <= 0) {
    d$rescaled <- d$fitted <- d$apex <- NA_real_
  } else {
    d$rescaled <- d$importance / top
    fit <- Iso::ufit(y = d$rescaled, x = d$iteration, type = "raw")
    d$fitted <- fit$y
    d$apex <- fit$mode
  }
  d
}
curves <- lapply(split(df, df$feature), fit_curve)
write.csv(do.call(rbind, curves), args[2], row.names = FALSE)
