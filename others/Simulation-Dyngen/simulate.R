# Generate a new realization of the bifurcating dyngen simulation.
library(dyngen)

args <- commandArgs(trailingOnly = TRUE)
script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1])
if (!file.exists(script)) script <- gsub("~+~", " ", script, fixed = TRUE)
here <- dirname(normalizePath(script, mustWork = TRUE))
out <- if (length(args)) args[1] else file.path(here, "generated")
cache <- if (length(args) > 1) args[2] else file.path(out, "cache")
dir.create(out, recursive = TRUE, showWarnings = FALSE)
dir.create(cache, recursive = TRUE, showWarnings = FALSE)

set.seed(1)
backbone <- backbone_bifurcating()
model <- initialise_model(
  backbone = backbone, num_cells = 1000, num_tfs = nrow(backbone$module_info),
  num_targets = 50, num_hks = 50, num_cores = 1,
  download_cache_dir = normalizePath(cache, mustWork = TRUE),
  simulation_params = simulation_default(
    total_time = 1000, census_interval = 2,
    ssa_algorithm = ssa_etl(tau = 300 / 3600),
    experiment_params = simulation_type_wild_type(num_simulations = 10)
  )
)
experiment <- generate_dataset(model, format = "none")$model$experiment
# Match dyngen's AnnData X and traj_progressions["from"].
counts <- as.matrix(experiment$counts_mrna + experiment$counts_premrna)
info <- experiment$cell_info
stopifnot(identical(rownames(counts), info$cell_id), ncol(counts) == 135)
table <- data.frame(cell_id = info$cell_id, segment = info$from,
                    sim_time = info$sim_time, counts, check.names = FALSE)
dest <- file.path(out, "dyngen.csv.gz")
con <- gzfile(dest, "wt")
tryCatch(write.csv(table, con, row.names = FALSE), finally = close(con))
message("Wrote ", dest)
