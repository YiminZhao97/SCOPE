# Wohlschlegel retina RNA preprocessing and SCOPE analysis

The [RNA input](data/retina_rna.h5ad) contains 5,412 cells from the
[day 59 human retina sample](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM7864384)
and 2,500 highly variable genes (HVGs). It includes log-normalized
expression, cell types, pseudotime, 50 principal components (PCs) and
RNA UMAP coordinates from the processed study data.

## Workflow

Run these commands from `analysis/Retina/RNA/`.

```bash
python preprocess/prepare_data.py
python SCOPE-Retina-RNA.py
```

| Step | Input | Output |
|---|---|---|
| 1. [Prepare the RNA input](preprocess/prepare_data.py) | `data/retina_rna.h5ad` | `data/retina_rna_scope.h5ad` |
| 2. [Run SCOPE](SCOPE-Retina-RNA.py) | `data/retina_rna_scope.h5ad` | `results/data_complete_results.h5ad` and `results/conformal_result.pkl` |

Use `--input_data` to specify an input file, `--output_data` for the
step 1 output and `--output_dir` for the step 2 results.

## Preprocessing and SCOPE inputs

1. **Expression.** We normalized each cell's counts across 23,519 genes
   to the median library size of 1,728.5 counts. We transformed each
   normalized count `x` using `log2(x + 0.1) - log2(0.1)` and selected
   2,500 HVGs with Scanpy's `cell_ranger` method.
2. **Cell filtering and labels.** We excluded 321 MuG and 16 BIP cells
   using `obs["BIP.type"]`. Among the remaining 5,075 cells, CON (239),
   HRZ (544) and RGC (1,546) supplied the initial labels. We left the
   2,746 MPC, Npre and cyNpre cells unlabelled (`TBD`).
3. **SCOPE.** We used `.X` for classification and the 50 PCs in
   `obsm["X_pca"]` for graph construction. Following
   [Finkbeiner et al. (2026)](https://www.biorxiv.org/content/10.64898/2026.05.20.726634v1.abstract),
   we used the pseudotime values stored in `obs["pseudotime"]` of the
   processed RNA H5AD file. We copied these values unchanged into
   `obs["palantir_pseudotime"]`. SCOPE recruited cells in descending
   pseudotime order. The [notebook](preprocess/explore_rna.ipynb) shows
   cell types and pseudotime on the RNA UMAP before and after filtering.
