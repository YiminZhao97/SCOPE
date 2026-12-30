# Enrich each full DEG list independently, retaining terms for the Fig. 4f comparison.
suppressPackageStartupMessages({
  library(clusterProfiler)
  library(org.Hs.eg.db)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) > 1) stop("Usage: Rscript go_enrichment.R [results_dir]")
script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
root <- if (length(args)) args[1] else file.path(dirname(normalizePath(script)), "results")
dir.create(file.path(root, "go"), showWarnings = FALSE, recursive = TRUE)

for (dataset in c("setty", "persad")) {
  calls <- read.csv(file.path(root, "tables", sprintf("deg_calls_%s.csv", dataset)))
  degs <- calls$gene[calls$deg %in% c(TRUE, "True")]
  if (!length(degs)) stop("No DEGs for ", dataset)
  ids <- bitr(degs, fromType = "SYMBOL", toType = "ENTREZID", OrgDb = "org.Hs.eg.db")
  ego <- enrichGO(gene = ids$ENTREZID, OrgDb = org.Hs.eg.db, ont = "ALL", pAdjustMethod = "BH",
                  pvalueCutoff = 1, qvalueCutoff = 1, readable = TRUE)
  if (is.null(ego)) stop("No GO terms returned for ", dataset)
  write.csv(as.data.frame(ego), file.path(root, "go", sprintf("%s.csv", dataset)), row.names = FALSE)
  message(dataset, ": ", length(degs), " DEGs, ", length(unique(ids$ENTREZID)), " Entrez IDs")
}
