# Principal curve simulation (Fig. 2a–d)

The repository includes [sim.h5ad](data/sim.h5ad), the preprocessed synthetic
input used for Fig. 2. It contains 800 cells, 240 genes, initial labels,
pseudotime and the original PCA coordinates. With the
[Python environment](../../README.md#tested-python-environment) installed,
the example needs no external data files, saved models or previous SCOPE results.
The [optional preprocessing steps](#optional-preprocessing) describe how to
generate the data and which intermediate files each step uses.

## Reproduce the Fig. 2 predictions

Run these commands from `analysis/Simulation/`.

```bash
python SCOPE-simulation.py
python evaluate.py
```

[SCOPE-simulation.py](SCOPE-simulation.py) reads `data/sim.h5ad` and writes
`results/sim/data_complete_results.h5ad` and `results/sim/conformal_result.pkl`.
[evaluate.py](evaluate.py) reads both files and reports the following
results for the supplied dataset.

| Labelled cells | Predicted cells | Iterations | Mean set size | Fate 1 coverage | Fate 2 coverage | Fate 3 coverage |
|---:|---:|---:|---:|---:|---:|---:|
| 147 | 653 | 24 | 1.648 | 99.41% | 100.00% | 97.90% |

All default paths are relative to `analysis/Simulation/`, even when you
launch the scripts from another directory. To use a different location,
pass `--input_data` and `--output_dir` to the SCOPE script and the same
output directory to `evaluate.py`. Relative paths supplied on the command
line are resolved from your current working directory.

For each fate, coverage is the fraction of unlabelled cells that can reach
that fate whose prediction set contains it. Each consecutive block of 200
cell IDs defines a segment. Segments 1, 3 and 4 lead to fates 1, 2 and 3,
respectively. Segment 2 can reach both fates 2 and 3.

The classifier uses all 240 genes in `.X`. The graph uses `obsm["X_pca"]`.
The script maps `obs["cluster"]` to terminal labels and `obs["pseudotime"]`
to the recruitment order. The label-spreading coefficient is 0.995 and
`omit_tail` is 0.23. The conformal miscoverage level is 0.1. Each forest
starts with 100 trees and adds 10 per iteration (seed 42). The graph uses
10 neighbors and 100 label-spreading iterations.

## Run a downsampled simulation

The [downsampled input](example/sim_downsampled.h5ad) contains 400 cells
and all 240 genes. We kept every other cell from the [Fig. 2 simulation](data/sim.h5ad),
starting with the first cell. This preserves 100 cells per segment,
their original IDs, initial labels, pseudotime and PCA coordinates.

Run these commands from `analysis/Simulation/`.

```bash
python SCOPE-simulation.py --input_data example/sim_downsampled.h5ad --output_dir results/downsampled
python evaluate.py results/downsampled
```

SCOPE starts with 76 labelled cells and predicts fates for the remaining
324 cells in 17 iterations. It writes `data_complete_results.h5ad` and
`conformal_result.pkl` to `results/downsampled/`.
The evaluation should report a mean prediction set size of 1.648.

## Optional preprocessing

Run these commands from `analysis/Simulation/`. The first step uses base R
(tested with R 4.4.2) and a fixed seed. These steps do not read or overwrite
the supplied `data/sim.h5ad`. Both preprocessing scripts accept the same
directory argument and default to `analysis/Simulation/generated/`.

```bash
Rscript preprocess/simulate.R
python preprocess/generate_anndata.py
python SCOPE-simulation.py --input_data generated/sim.h5ad --output_dir results/regenerated
python evaluate.py results/regenerated
```

| Step | Input | Output |
|---|---|---|
| 1. [Simulate cells and genes](preprocess/simulate.R) | Four segments and seed 10, defined in the R script | `generated/sim.csv` and `generated/sim_pseudotime.csv` in matching cell order |
| 2. [Compute PCA and assign labels](preprocess/generate_anndata.py) | Both CSVs from step 1 | `generated/sim.h5ad` with the highly variable gene mask, PCA coordinates, pseudotime and cluster labels |
| 3. [Run SCOPE](SCOPE-simulation.py) | `generated/sim.h5ad` | `results/regenerated/data_complete_results.h5ad` and `results/regenerated/conformal_result.pkl` |

Cells in Leiden clusters 4, 5 and 10 with pseudotime above 0.80 supply
terminal labels. All other cells receive `TBD`.
