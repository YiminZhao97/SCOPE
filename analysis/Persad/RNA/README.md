# Persad RNA preprocessing and SCOPE analysis

Download [cd34_multiome_rna.h5ad](https://dp-lab-data-public.s3.amazonaws.com/SEACells-multiome/cd34_multiome_rna.h5ad)
from SEACells and place it in `analysis/Persad/RNA/data/`. The input contains
6,881 cells and 12,464 genes, including 2,499 highly variable genes (HVGs)
identified by the supplied `var["highly_variable"]` mask.

## Workflow

Run these commands from `analysis/Persad/RNA/`.

```bash
python preprocess/run_palantir.py
python preprocess/filter_cells.py
python preprocess/run_vae.py
python SCOPE-Persad-RNA.py
python downstream_analysis/branchpoint_analysis.py
```

Steps 1–3 read and write files in `data/`. Steps 4 and 5 write to `results/`.

| Step | Input | Output |
|---|---|---|
| 1. [Run Palantir](preprocess/run_palantir.py) | `cd34_multiome_rna.h5ad` | `cd34_multiome_rna_palantir.h5ad` |
| 2. [Filter cells](preprocess/filter_cells.py) | H5AD from step 1 | `cd34_multiome_rna_palantir_without_cDC_CLP.h5ad` |
| 3. [Train the VAE](preprocess/run_vae.py) | H5AD from step 2 | `checkpoint.pt` and `cd34_multiome_rna_palantir_without_cDC_CLP_vae.h5ad` |
| 4. [Run SCOPE](SCOPE-Persad-RNA.py) | H5AD from step 3 | `results/data_complete_results.h5ad` and `results/conformal_result.pkl` |
| 5. [Analyze the Mono–Ery branchpoint](downstream_analysis/branchpoint_analysis.py) | H5AD from step 3, both files from step 4, [Mellon densities](downstream_analysis/persad_mellon_density.csv) and [TF list](downstream_analysis/persad_tfs.txt) | Five CSVs in `results/tables/` and Fig. 4c, 4h and 4j in `results/figures/` |

Use `--input_data` to specify the input H5AD, `--output_data` for the
preprocessing output and `--output_dir` for the results in steps 4 and 5.
If you change the SCOPE output directory, pass it to step 5 as `--results_dir`.

## Preprocessing and SCOPE inputs

1. **Palantir.** We saved the raw counts in `layers["counts"]` and
   log-normalized expression across all 6,881 cells. We computed 30
   principal components (PCs) from the 2,499 supplied HVGs and used
   them to compute 10 diffusion components. We ran Palantir with the
   starting cell and six terminal cells listed in the script.
2. **Cell filtering.** We removed 369 CLP and 126 cDC cells, retaining
   6,386 cells and their Palantir pseudotime. The [notebook](preprocess/explore_palantir_pseudotime.ipynb)
   shows pseudotime quantiles on the RNA UMAP.
3. **VAE.** We trained the VAE on raw counts for the 2,499 HVGs, using
   the first 90% of cells for training and the rest for validation.
4. **SCOPE.** We used `obsm["imputed_hvg"]` for classification, the
   10-dimensional `obsm["vae_latent_space"]` for graph construction and
   `obs["palantir_pseudotime"]` for recruitment. Initial labels were DC
   (252 pDC cells), Ery (655 cells) and Mono (513 cells). The remaining
   4,966 cells were unlabelled (`TBD`).

## Mellon density for the RNA branchpoint

Palantir, the VAE and SCOPE used the 2,499 HVGs supplied by SEACells.
For Mellon, we independently selected 2,000 HVGs from all 12,464 genes
using log-normalized expression across all 6,881 cells and computed 50 PCs.
After excluding the 369 CLP cells, we used these PCs to compute 20
diffusion components for the remaining 6,512 cells. We then fit
[Mellon](preprocess/run_mellon_seacell.py) to the diffusion coordinates
to estimate each cell’s log density.

## Mono–Ery branchpoint and TF importance

- **Fig. 4c.** We matched Mellon log densities to the 6,386 RNA cells by ID
  and kept cells with prediction sets `{Ery}`, `{Mono}` or `{Ery, Mono}`.
  We found 40 nearest neighbors per cell, including the cell itself,
  in the 30-PC space from step 1. We followed increasing density through
  neighbors whose prediction sets contained all fates of the current cell.
  We selected the cluster with the most `{Ery, Mono}` cells.
  `branchpoint_clusters.csv` lists all clusters. `branchpoint_cells.csv`
  lists the selected cells and their Palantir fate probabilities.
- **Entropy.** `branchpoint_summary.csv` reports the slope of SCOPE label
  entropy against pseudotime and the fraction of 5,000 equally sized
  samples of eligible cells with a more negative slope (seed 2025).
- **Fig. 4h and 4j.** We weighted each iteration’s feature importances by
  the fraction of branchpoint cells recruited in that iteration. Of the
  2,499 HVGs, 198 matched the human TF list v1.01 (Lambert et al., 2018)
  by gene symbol. `tf_importance.csv` ranks these TFs separately for Mono
  and Ery, breaking ties in feature order. `key_tf_ranks.csv` reports the
  ranks of CEBPD, GATA2 and NFIA.
