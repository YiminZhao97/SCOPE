"""Assign Setty terminal labels from Leiden clusters and compute Palantir pseudotime."""
import argparse
from pathlib import Path

import palantir
import pandas as pd
import scanpy as sc

DATA = Path(__file__).resolve().parents[1] / 'data'
INPUT = DATA / 'marrow_sample_scseq_counts.h5ad'
OUTPUT = DATA / 'data_palantir_pseudotime_leiden_clustering.h5ad'
START_CELL = 'Run5_164698952452459'
TERMINALS = pd.Series({
    'Run5_131097901611291': 'DC',
    'Run5_134936662236454': 'Mono',
    'Run4_200562869397916': 'Ery',
})


def cluster_cells(data):
    data.layers['counts'] = data.X.copy()
    sc.pp.normalize_per_cell(data)
    palantir.preprocess.log_transform(data)
    sc.pp.highly_variable_genes(data, flavor='cell_ranger')
    sc.pp.pca(data)
    palantir.utils.run_diffusion_maps(data, n_components=5)
    palantir.utils.determine_multiscale_space(data)
    sc.pp.neighbors(data)
    sc.tl.umap(data)
    sc.tl.leiden(data, resolution=0.99, random_state=0, n_iterations=-1)


def assign_labels(data):
    clusters = data.obs['leiden'].astype(str)
    terminal_clusters = clusters.loc[TERMINALS.index]
    if not terminal_clusters.is_unique:
        raise ValueError('Each Setty terminal cell must belong to a distinct Leiden cluster.')
    mapping = dict(zip(terminal_clusters, TERMINALS))
    data.obs['cluster'] = clusters.map(mapping).fillna('TBD')


def run_palantir(data):
    palantir.core.run_palantir(data, START_CELL, num_waypoints=500, terminal_states=TERMINALS.copy())


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input_data', type=Path, default=INPUT)
    parser.add_argument('--output_data', type=Path, default=OUTPUT)
    args = parser.parse_args()
    if not args.input_data.is_file():
        parser.error(f'Missing {args.input_data}. See analysis/Setty/README.md for the Setty counts file.')
    data = sc.read_h5ad(args.input_data)
    cluster_cells(data)
    assign_labels(data)
    run_palantir(data)
    args.output_data.parent.mkdir(parents=True, exist_ok=True)
    data.write_h5ad(args.output_data)


if __name__ == '__main__':
    run()
