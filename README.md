# SCOPE: Localizing fate-decision states and their regulatory drivers in single-cell differentiation

## SCOPE

SCOPE is a framework for localizing fate-decision states and their regulatory drivers in single-cell data. SCOPE models differentiation as a progression where cells transition from multipotent to committed states, and formalizes this process using conformal prediction to quantify fate uncertainty. By generating calibrated prediction sets of plausible terminal fates for each cell, SCOPE captures both the continuity of cellular trajectories and the discrete boundaries of lineage commitment. SCOPE is designed to work with high-dimensional single-cell and multi-omic data, enabling the identification of branchpoints and the timing of regulatory events such as epigenetic priming.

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
