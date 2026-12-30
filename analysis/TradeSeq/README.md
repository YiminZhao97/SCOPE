# tradeSeq analysis of the Setty and Persad branchpoints

We compared erythroid (Ery) and monocyte (Mono) expression trajectories
within the branchpoint identified by SCOPE in each dataset (Fig. 4d–f).

## Inputs

Complete the [Setty](../Setty/README.md#workflow) and
[Persad RNA](../Persad/RNA/README.md#workflow) workflows through step 5.
For each dataset, use the VAE output from step 3 and the matching
`results/tables/branchpoint_cells.csv` from step 5.

| Dataset | H5AD in the dataset's `data/` directory | Branchpoint cells | Genes |
|---|---|---:|---:|
| Setty | `data_palantir_pseudotime_leiden_clustering_mellon_vae.h5ad` | 300 | 16,106 |
| Persad RNA | `cd34_multiome_rna_palantir_without_cDC_CLP_vae.h5ad` | 681 | 12,464 |

## Workflow

Run these commands from `analysis/TradeSeq/`. Use the
[Python environment](../../README.md#tested-python-environment) and R 4.4.1.
For fitting we used tradeSeq 1.20.0, BiocParallel 1.40.2, Matrix 1.7-3,
mgcv 1.9-3 and edgeR 4.4.2. For Gene Ontology (GO) enrichment we used
clusterProfiler 4.12.0, org.Hs.eg.db 3.19.1 and GO.db 3.19.1.

```bash
python export_inputs.py
Rscript run_tradeseq.R results 8
python call_degs.py
Rscript go_enrichment.R
python plot_results.py
```

All paths in the table below are relative to `results/`. Replace
`<dataset>` with `setty` or `persad`.

| Step | Input | Output |
|---|---|---|
| 1. [Export branchpoint data](export_inputs.py) | The H5AD and cell list for each dataset | `tradeseq/<dataset>/counts.mtx`, `genes.txt`, `cells.csv` and `hvg_means.csv` |
| 2. [Fit tradeSeq](run_tradeseq.R) | `counts.mtx`, `genes.txt` and `cells.csv` | Ten `pattern_test_seed_<seed>.csv` files in each dataset's directory |
| 3. [Call differentially expressed genes (DEGs)](call_degs.py) | The ten test files and `genes.txt` per dataset | `tables/deg_calls_<dataset>.csv` |
| 4. [Test GO enrichment](go_enrichment.R) | Both DEG tables | `go/setty.csv` and `go/persad.csv` |
| 5. [Generate Fig. 4d–f](plot_results.py) | Both sets of HVG means, DEG calls and GO results | `tables/fig4_summary.csv`, panel CSVs in `tables/` and PDF and PNG plots in `figures/` |

Step 1 accepts `--setty_data`, `--persad_data`, `--setty_cells` and
`--persad_cells` for custom inputs. To change the results directory, pass
the same path to each Python script with `--output_dir` and as the first
argument to each R script. The second argument to step 2 sets the number
of workers. To run one fit, append the dataset and seed, for example
`Rscript run_tradeseq.R results 8 setty 42`.

## Analysis

1. **Differential expression.** We matched branchpoint cells by barcode
   and exported the raw counts of all genes from `layers["counts"]`.
   Rows of `counts.mtx` follow `genes.txt` and columns follow `cells.csv`.
   Both lineages used the same Palantir pseudotime. We normalized each
   cell's Ery and Mono fate probabilities to sum to one and used them
   as lineage weights in `fitGAM` with six knots. Because `fitGAM` samples
   lineage assignments, we ran `patternTest` with ten seeds (42 and 1–9).
   We applied Benjamini–Hochberg correction separately within each dataset
   and seed. A gene was a DEG if its adjusted p-value was below 0.05 in
   **at least five of the ten runs**. This yielded 37 Setty and 413 Persad DEGs.
2. **Fig. 4d.** We compared DEG calls for the 1,179 genes that were highly
   variable in both datasets using a two-sided Fisher's exact test.
3. **Fig. 4e.** We assigned each branchpoint cell to the lineage with the
   higher Palantir fate probability, excluding ties. For each highly variable
   gene (HVG), we averaged the VAE-imputed counts in `obsm["imputed_hvg"]`
   separately for Ery-biased and Mono-biased cells. We then calculated
   `log2(mean_Ery / mean_Mono)` for the 109 shared HVGs called as DEGs in
   at least one dataset. All group means were positive, so we used no
   pseudocount. Pearson's correlation between the Setty and Persad log₂
   fold changes was 0.92. The file `tables/fig4e_log2fc.csv` contains the
   group means, DEG calls and log₂ fold changes for each gene plotted in
   `figures/fig4e_fold_change.pdf`.
4. **Fig. 4f.** We mapped each full DEG list to Entrez IDs and ran
   `enrichGO` with `ont = "ALL"`, the default background and Benjamini–Hochberg
   correction. Thirteen terms had adjusted p-values below 0.05 in both
   datasets. `fig4f_go_barplot` shows the three homeostasis terms, which
   had the lowest adjusted p-values in Setty among the shared terms.
   `fig4f_go_all_shared_terms` shows all 13.
