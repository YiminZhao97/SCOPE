# SCOPE: Localizing fate-decision states and prioritizing their regulators in single-cell differentiation

## SCOPE

SCOPE is a framework for localizing fate-decision states and their regulators in single-cell data. SCOPE models differentiation as a progression where cells transition from multipotent to committed states, and formalizes this process using conformal prediction to quantify fate uncertainty. By generating empirically calibrated prediction sets of plausible terminal fates for each cell, SCOPE captures both the continuity of cellular trajectories and the discrete boundaries of lineage commitment. SCOPE is designed to work with high-dimensional single-cell and multi-omic data, enabling the identification of branchpoints and the timing of regulatory events such as epigenetic priming.

## Installation

### Tested Python environment

Use [the pinned requirements](requirements.txt) on Linux x86_64
with CPython 3.12.7 and CPU PyTorch. The file pins direct and transitive
Python dependencies. In particular, use Palantir 1.4.4 with pandas 2.2.3.
With pandas 3.0.2, Palantir can fail while computing fate probabilities
with `ValueError: assignment destination is read-only`.

Start in the repository root with a fresh virtual environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install "pip==24.2"
python -m pip install -r requirements.txt
python -m pip check
LOKY_MAX_CPU_COUNT=2 python -B -m unittest discover -s tests -v -b
```

Expect `No broken requirements found.` and three passing tests (`OK`).
The [integration test](tests/test_palantir_scope.py) generates 120 synthetic
cells, computes PCA, diffusion maps, Palantir pseudotime and fate probabilities,
then runs SCOPE on the 60 unlabelled cells in six iterations. It writes and
reloads both SCOPE output files in a temporary directory. No input downloads
are needed for the tests. The lock covers the Python CPU workflow. The R
analyses and CUDA training require separate environments.

To import SCOPE from another directory, run the following from the repository root.

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
```

## Quick Start

### Reproduce the Setty branchpoint and TF ranks

The [interactive notebook](quick_start.ipynb) uses [setty.h5ad](analysis/Setty/example/setty.h5ad),
which includes all 4,142 cells, 4,281 highly variable genes and the
preprocessing needed for the analysis. No additional data downloads or
model checkpoints are needed.

Activate the [tested Python environment](#tested-python-environment).
From the repository root, launch JupyterLab and run the notebook cells in order.

```bash
python -m pip install -c requirements.txt jupyterlab==4.7.0 ipykernel==7.4.0
python -m jupyterlab quick_start.ipynb
```

SCOPE starts with 847 labelled cells and predicts fates for 3,295 cells
in 52 rounds. The notebook highlights 300 Mono–Ery branchpoint cells
(Fig. 4b) and ranks 378 transcription factors for monocyte differentiation
(Fig. 4g). CEBPA ranks 8th and CEBPD ranks 26th. The results, tables and
figures are saved in `analysis/Setty/results/quick_start/`.

The [Setty workflow](analysis/Setty/README.md#example-input) includes
commands to run the same analysis from the repository root without Jupyter.

### Run the Fig. 2 simulation

To run the [Fig. 2 simulation](analysis/Simulation/README.md) from the
repository root, use the included [sim.h5ad](analysis/Simulation/data/sim.h5ad).
This example requires no external data downloads.

```bash
python analysis/Simulation/SCOPE-simulation.py
python analysis/Simulation/evaluate.py
```

The run writes `data_complete_results.h5ad` and `conformal_result.pkl` to
`analysis/Simulation/results/sim/`. Expect 653 predictions in 24 iterations
and a mean set size of 1.648.

### Using your own data

```python
import anndata as ad
from main import SCOPE

# Load your data (must have Palantir pseudotime already computed)
data = ad.read_h5ad('your_data.h5ad')

# Create terminal_state_cluster column
# Set known terminal states to their labels, unknown cells to 'TBD'
data.obs['terminal_state_cluster'] = ...

# Initialize SCOPE
scope = SCOPE(
    data=data,
    feature_key='imputed_hvg',      # Key in data.obsm with features
    latent_key='vae_latent_space',  # Key in data.obsm with latent space
    alpha=0.1,                       # Label spreading parameter
    iter_graph=100,                  # Label spreading iterations
    initial_trees=100                # Initial RF trees
)

# Run SCOPE pipeline
scope.prepare_data() \
     .initialize_conformal_result() \
     .build_graph() \
     .initialize_classifiers() \
     .run_all() \
     .save_results('output_dir')
```

## Required Data Format

Your AnnData object must contain:

### `.obs` (cell metadata)
- `terminal_state_cluster`: Cell fate labels
  - Known terminal states: 'Monocyte', 'Neutrophil', etc.
  - Unknown cells: 'TBD' (To Be Determined)
- `palantir_pseudotime`: Pseudotime values from Palantir

### `.obsm` (multidimensional annotations)
- Feature matrix (e.g., `imputed_hvg`): Cell x genes matrix for classification
  - **OR** use `.X` directly if no imputation available (set `use_X=True`)
- Latent space (e.g., `vae_latent_space`): Low-dimensional embedding for graph construction

See [API.md](API.md) for detailed class methods, parameters, output format, and example datasets.

## Preprocessing for the manuscript analyses

Each note lists the steps in order, the files read and written at each step,
and checks on the cells and features passed to SCOPE. Counts refer to the
saved manuscript inputs. The manuscript runs reused precomputed inputs.

| Analysis | Starting point | Cells × classifier features |
|---|---|---:|
| [Persad RNA](analysis/Persad/RNA/README.md) | CD34 RNA counts | 6,386 × 2,499 |
| [Weinreb (LARRY)](analysis/Weinreb/README.md) | Preprocessed expression and cell metadata | 129,929 × 3,340 |
| [Setty](analysis/Setty/README.md) | Marrow RNA counts | 4,142 × 4,281 |
| [Persad ATAC](analysis/Persad/ATAC/README.md) | CD34 ATAC, RNA pseudotime and peak–gene links | 6,386 × 793 |
| [Wohlschlegel (retina)](analysis/Retina/README.md) | Annotated RNA and ATAC objects and peak–gene links | 5,075 × 2,500 RNA or 21,165 ATAC |
| [Simulation](analysis/Simulation/README.md) | Four-segment simulation (Fig. 2) | 800 × 240 |

The dataset notes identify which files to download, which inputs are
included and which steps create intermediate files. Each SCOPE entry
point takes `--output_dir` and writes
`data_complete_results.h5ad` and `conformal_result.pkl` there.
See the [output format](API.md) for details.

## Citation

SCOPE manuscript is available from [bioRxiv](https://www.biorxiv.org/content/10.64898/2026.04.07.717037v1.supplementary-material). If you use SCOPE for your work, please cite our paper.

```
@article{zhao2026scope,
  title={SCOPE: Localizing fate-decision states and their regulatory drivers in single-cell differentiation},
  author={Zhao, Yimin and Finkbeiner, Connor and Setty, Manu and Lin, Kevin},
  journal={bioRxiv},
  pages={2026--04},
  year={2026},
  publisher={Cold Spring Harbor Laboratory}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contact

For questions or issues, please contact [ymzhao97@uw.edu](mailto:ymzhao97@uw.edu)
