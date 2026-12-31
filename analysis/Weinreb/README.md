# Weinreb (LARRY) preprocessing and analysis

## Input files

Create `analysis/Weinreb/data/` and place both files there.

- `Complete_LARRY_dataset_adata_preprocessed.h5ad` — the full [CoSpar 130K dataset](https://cospar.readthedocs.io/en/stable/cospar.datasets.hematopoiesis_130K.html).
  Keep all 130,887 cells, including those without clone labels.
- `stateFate_inVitro_metadata.txt.gz` — the [Weinreb in vitro metadata for experiment 1](https://github.com/AllonKleinLab/paper-data/tree/master/Lineage_tracing_on_transcriptional_landscapes_links_state_to_fate_during_differentiation).

## Workflow

Steps 1–3 read and write files in `data/`. Step 4 writes the predictions to
`results/`. Keep the H5AD files from steps 1 and 3 for the
[downstream analyses](#downstream-analysis).

| Step | Input | Output |
|---|---|---|
| 1. [Assign cell IDs](#assign-cell-ids) | Both input files | `Complete_LARRY_dataset_adata_preprocessed_barcodes.h5ad` |
| 2. [Run Palantir](preprocess/run_palantir.ipynb) | H5AD from step 1 | `Complete_LARRY_dataset_adata_preprocessed_barcodes_palantir.h5ad` |
| 3. [Estimate density with Mellon](preprocess/run_mellon_larry.py) | H5AD from step 2 | `Complete_LARRY_dataset_adata_preprocessed_barcodes_palantir_mellon.h5ad` |
| 4. [Run SCOPE](SCOPE-Larry.py) | H5AD from step 3 | `results/data_complete_results.h5ad` and `results/conformal_result.pkl` |
| 5a. [Analyze prediction sets](downstream_analysis/prediction_set_analysis.py) | H5AD files from steps 1 and 3 and both files from step 4 | Four CSVs in `results/tables/` and Fig. 2f–g and 3b in `results/figures/` |
| 5b. [Analyze branchpoints](downstream_analysis/branchpoint_analysis.py) | Same inputs as 5a and the [TF list](downstream_analysis/weinreb_tfs.txt) | Seven CSVs in `results/tables/` and Fig. 3d–i in `results/figures/` |

### Assign cell IDs

Run this code from `analysis/Weinreb/data/`. Cell barcodes can repeat across
libraries, so combine the library and barcode to form a unique cell ID.
Keep both files in their original row order.

```python
import anndata as ad
import pandas as pd

data = ad.read_h5ad("Complete_LARRY_dataset_adata_preprocessed.h5ad")
meta = pd.read_csv("stateFate_inVitro_metadata.txt.gz", sep="\t", dtype=str)
ids = pd.Index(meta["Library"] + ":" + meta["Cell barcode"])
assert data.shape == (130887, 25289)
assert len(ids) == data.n_obs and ids.is_unique and not ids.hasnans
assert (meta["Time point"].astype(float).to_numpy()
        == data.obs["Time_Point"].astype(float).to_numpy()).all()
data.obs_names = ids
data.write_h5ad("Complete_LARRY_dataset_adata_preprocessed_barcodes.h5ad")
```

### Run Palantir, Mellon and SCOPE

Run [run_palantir.ipynb](preprocess/run_palantir.ipynb) from top to bottom
with the kernel in `analysis/Weinreb/preprocess/`. The notebook removes
101 pDC and 857 Lymphoid cells, computes 30 diffusion components and runs
Palantir with one day 2 starting cell, eight day 6 endpoints and 500 waypoints.

Then run these commands from `analysis/Weinreb/`.

```bash
python preprocess/run_mellon_larry.py
python SCOPE-Larry.py
```

Mellon estimates density from `obsm["DM_EigenVectors"]` and adds
`mellon_log_density` and `mellon_log_density_clipped` to `obs`.

The [Palantir](preprocess/explore_palantir_pseudotime.ipynb) and
[Mellon](preprocess/explore_larry_mellon_result.ipynb) exploration notebooks
are optional checks on the outputs of steps 2 and 3.

## SCOPE analysis

The analysis used 3,340 highly variable genes for classification and
Palantir pseudotime to order cells for recruitment. For label spreading,
the script builds a sparse 10-neighbor graph from the 40 principal
components in `obsm["X_pca"]`.

SCOPE assigned initial labels to day 6 cells whose `state_info` was
Monocyte, Neutrophil, Baso, Mast, Erythroid, Meg, Eos or Ccr7_DC.
Of the 129,929 cells, 36,096 received a terminal label and 93,833
were marked `TBD`.

Each random forest started with 100 trees (seed 42) and added 50 trees
in each subsequent round. SCOPE completed 261 recruitment rounds.

## Downstream analysis

After step 4, run these commands in either order from `analysis/Weinreb/`.

```bash
python downstream_analysis/prediction_set_analysis.py
python downstream_analysis/branchpoint_analysis.py
```

Both scripts use `obsm["X_clone"]` from step 1 to count clone members
before cell filtering. They retain clone IDs for clones with at least
five cells and match them by cell ID to the annotations in the step 3
H5AD. Step 4 provides the SCOPE predictions and feature importances.

| Analysis | Output files in `results/tables/` |
|---|---|
| Day 2 and 4 coverage and prediction set sizes (Fig. 2f–g) | `fig2f_coverage.csv`, `fig2g_set_size.csv` |
| Set sizes across all unlabelled cells (Fig. 3b) and day 4 clonal coverage | `fig3b_set_size_share.csv`, `prediction_set_claims.csv` |
| Meg–Ery and Mono–Neu branchpoints (Fig. 3d, f–g) | `branchpoint_cells.csv`, `branchpoint_clusters.csv`, `branchpoint_summary.csv` |
| Entropy slopes for both branchpoints (Meg–Ery shown in Fig. 3e) | `entropy_test_5000.csv`, `entropy_null_draws_5000.csv` |
| Transcription factor (TF) importance and ranks (Fig. 3h–i) | `tf_importance.csv`, `key_tf_ranks.csv` |

**Clonal coverage.** For each undifferentiated day 4 cell with a labelled
day 6 clone member, we checked whether its prediction set contained at
least one day 6 fate observed in that clone.

**Branchpoints.** For each fate pair, we retained cells whose prediction
set contained either fate alone or both together. We used 30 neighbors in
PCA space and Mellon log density from step 3 to identify density clusters.
We selected the cluster with the most cells assigned both fates.

**Density plots.** Fig. 3f–g show Mellon log density against the percentile
rank of Palantir pseudotime across all 129,929 cells. Within the plotted
range, we show all branchpoint cells and labelled day 6 cells of the two
fates. We sampled other cells whose prediction sets included either fate
with probability 0.5 (seed 0). Shading marks the interquartile range of
branchpoint pseudotime ranks.

**Entropy and TF importance.** We compared the slope of label entropy
against pseudotime at each branchpoint with slopes from 5,000 random
subsets of the same size drawn from its candidate cells (seed 2025).
We matched the 3,340 highly variable genes to the Lambert et al. (2018)
human TF list v1.01 by gene symbol, ignoring case. For each of the 200
matches, we weighted each round's importance by the fraction of branchpoint
cells recruited in that round.

To change the input paths, use `--barcode_data` for the step 1 H5AD,
`--input_data` for the step 3 H5AD and `--results_dir` for the directory
containing both step 4 outputs. The scripts write tables and figures
(PDF and PNG) under `--results_dir` unless you specify `--output_dir`.
