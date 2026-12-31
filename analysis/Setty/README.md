# Setty preprocessing and SCOPE analysis

## Example input

The [quick start notebook](../../quick_start.ipynb) reads [setty.h5ad](example/setty.h5ad),
a compact copy of the saved output of [preprocessing step 3](#workflow).
It contains all 4,142 cells, their initial labels, Palantir pseudotime and
fate probabilities, Mellon log density, PCA and UMAP coordinates, the VAE
embedding and imputed expression for 4,281 highly variable genes.
Expression is stored in `obsm["imputed_hvg"]` in gene order. We omitted
raw counts and left `X` empty. SCOPE computes the prediction sets and
feature importances during the run.

To reproduce Figs. 4b, 4g and 4i from the **repository root**, run

```bash
export LOKY_MAX_CPU_COUNT=3
python analysis/Setty/SCOPE-Setty.py --input_data analysis/Setty/example/setty.h5ad --output_dir analysis/Setty/results/full
python analysis/Setty/downstream_analysis/branchpoint_analysis.py --input_data analysis/Setty/example/setty.h5ad --results_dir analysis/Setty/results/full
```

Check `analysis/Setty/results/full/tables/branchpoint_summary.csv` for
300 selected cells, of which 293 have the joint Mono–Ery prediction.
`tables/key_tf_ranks.csv` reports CEBPA at rank 8 and CEBPD at rank 26
for Mono. The UMAP and TF plots are in `figures/`.

## Start from counts

Download [marrow_sample_scseq_counts.h5ad](https://dp-lab-data-public.s3.amazonaws.com/palantir/marrow_sample_scseq_counts.h5ad)
from the Palantir example data and place it in `analysis/Setty/data/`.
Keep all 4,142 cells and 16,106 genes in the input file.

## Workflow

Run these commands from `analysis/Setty/`.

```bash
python preprocess/run_leiden_palantir.py
python preprocess/run_mellon.py
python preprocess/run_vae.py
python SCOPE-Setty.py
python downstream_analysis/branchpoint_analysis.py
```

Steps 1–3 read and write files in `data/`. Steps 4 and 5 write to `results/`.

| Step | Input | Output |
|---|---|---|
| 1. [Leiden and Palantir](preprocess/run_leiden_palantir.py) | `marrow_sample_scseq_counts.h5ad` | `data_palantir_pseudotime_leiden_clustering.h5ad` |
| 2. [Mellon](preprocess/run_mellon.py) | H5AD from step 1 | `data_palantir_pseudotime_leiden_clustering_mellon.h5ad` |
| 3. [VAE](preprocess/run_vae.py) | H5AD from step 2 | `checkpoint.pt` and `data_palantir_pseudotime_leiden_clustering_mellon_vae.h5ad` |
| 4. [SCOPE](SCOPE-Setty.py) | H5AD from step 3 | `results/data_complete_results.h5ad` and `results/conformal_result.pkl` |
| 5. [Mono–Ery branchpoint](downstream_analysis/branchpoint_analysis.py) | H5AD from step 3, both files from step 4 and [the TF list](downstream_analysis/setty_tfs.txt) | Five CSVs in `results/tables/` and Fig. 4b, 4g and 4i in `results/figures/` |

Each preprocessing script accepts `--input_data` and `--output_data`.
The VAE saves its checkpoint alongside the output H5AD. Use `--input_data`
and `--output_dir` to override the SCOPE paths. For step 5, pass the same
H5AD to `--input_data` and the SCOPE output directory to `--results_dir`.
To save the tables and figures elsewhere, set `--output_dir` in step 5.

## Preprocessing details

1. Preserve the raw counts in `layers["counts"]`, normalize expression,
   log-transform it and select highly variable genes using the Cell Ranger
   method. Compute PCA, five diffusion components, UMAP and Leiden clusters
   (resolution 0.99). Label the clusters containing `Run5_131097901611291`,
   `Run5_134936662236454` and `Run4_200562869397916` as DC, Mono and Ery,
   respectively. Mark all other cells as `TBD`. Run Palantir from
   `Run5_164698952452459` with 500 waypoints and the three terminal cells.
   The [interactive notebook](preprocess/run_leiden_and_palantir.ipynb) runs the same
   step with plots. Use either the script or the notebook.
2. Estimate Mellon density from `obsm["DM_EigenVectors"]` and store the
   log density and its clipped values in `obs`.
3. Train the VAE on the counts of the highly variable genes, using the
   first 90% of cells for training and the rest for validation. The
   analysis used the saved VAE features. Training a new VAE can produce
   different coordinates and predictions.

## SCOPE inputs

The analysis used 847 labelled cells (266 DC, 341 Mono and 240 Ery)
and 3,295 unlabelled cells. SCOPE takes initial labels from `obs["cluster"]`
and orders cells by `obs["palantir_pseudotime"]`. The classifiers use the
4,281 columns of `obsm["imputed_hvg"]` in highly variable gene order.
The graph uses the 10 columns of `obsm["vae_latent_space"]`.

## Mono–Ery branchpoint and TF importance

- **Fig. 4b.** Keep cells with prediction sets `{Ery}`, `{Mono}` or
  `{Ery, Mono}`. Find 35 nearest neighbors in PCA space, including the
  cell itself. Follow increasing Mellon log density through neighbors
  whose prediction sets contain every fate of the current cell. Select
  the cluster with the most `{Ery, Mono}` cells and highlight it on the UMAP.
  `branchpoint_clusters.csv` lists all clusters and `branchpoint_cells.csv`
  lists the selected cells with their Palantir fate probabilities.
- **Entropy.** Fit the slope of SCOPE label entropy against Palantir
  pseudotime in the branchpoint. Draw 5,000 samples of the same size
  from the eligible cells without replacement within each draw (seed 2025).
  `branchpoint_summary.csv` reports the slope, the fraction of draws
  with a more negative slope and the branchpoint cell counts.
- **Fig. 4g and 4i.** Weight each iteration’s feature importances by
  the fraction of branchpoint cells recruited in that iteration.
  [setty_tfs.txt](downstream_analysis/setty_tfs.txt) contains the 378
  exact gene symbol matches between the 4,281 highly variable genes
  and the human TF list v1.01 (Lambert et al., 2018), in feature order.
  Rank TFs separately for Mono and Ery, breaking ties in feature order.
  `tf_importance.csv` lists all scores and ranks. `key_tf_ranks.csv`
  reports ranks for CEBPA, CEBPD, GATA1, GATA2 and NFIA. The
  `order_holds` column indicates whether all highlighted TFs for that
  lineage outrank the highlighted TFs for the other lineage.

Each panel is saved as a PDF and a PNG.
