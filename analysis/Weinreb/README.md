# Weinreb (LARRY) preprocessing and analysis

## Input files

Create `analysis/Weinreb/data/` and place both files there.

- `Complete_LARRY_dataset_adata_preprocessed.h5ad` — the full [CoSpar 130K dataset](https://cospar.readthedocs.io/en/stable/cospar.datasets.hematopoiesis_130K.html).
  Keep all 130,887 cells, including those without clone labels.
- `stateFate_inVitro_metadata.txt.gz` — the [Weinreb in vitro metadata for experiment 1](https://github.com/AllonKleinLab/paper-data/tree/master/Lineage_tracing_on_transcriptional_landscapes_links_state_to_fate_during_differentiation).

## Workflow

Steps 1–3 read and write files in `data/`. Step 4 writes the predictions to `results/`.

| Step | Input | Output |
|---|---|---|
| 1. [Assign cell IDs](#assign-cell-ids) | Both input files | `Complete_LARRY_dataset_adata_preprocessed_barcodes.h5ad` |
| 2. [Run Palantir](preprocess/run_palantir.ipynb) | H5AD from step 1 | `Complete_LARRY_dataset_adata_preprocessed_barcodes_palantir.h5ad` |
| 3. [Estimate density with Mellon](preprocess/run_mellon_larry.py) | H5AD from step 2 | `Complete_LARRY_dataset_adata_preprocessed_barcodes_palantir_mellon.h5ad` |
| 4. [Run SCOPE](SCOPE-Larry.py) | H5AD from step 3 | `results/data_complete_results.h5ad` and `results/conformal_result.pkl` |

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
