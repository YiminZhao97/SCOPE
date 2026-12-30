"""Run SCOPE on the Weinreb (LARRY) dataset."""
import argparse
from pathlib import Path
import sys

import anndata as ad
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import minimum_spanning_tree
from sklearn.neighbors import NearestNeighbors

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from main import SCOPE

TERMINAL_TYPES = ('Monocyte', 'Neutrophil', 'Baso', 'Mast', 'Erythroid', 'Meg', 'Eos', 'Ccr7_DC')


def sparse_graph(z, knn=10):
    """Algebraically match kevin_graph without its dense n-by-n matrices."""
    n = len(z)
    knn = min(knn, n - 1)
    nbrs = NearestNeighbors(n_neighbors=knn, metric='euclidean').fit(z)
    adjacency = nbrs.kneighbors_graph(z, mode='distance')
    mst = minimum_spanning_tree(adjacency)
    mst = mst.maximum(mst.T)
    mutual = adjacency.minimum(adjacency.T).tocoo()
    local = NearestNeighbors(n_neighbors=knn + 1).fit(z).kneighbors(z)[0][:, 1:].mean(axis=1)
    if np.any(local <= 0):
        raise ValueError('Zero local bandwidth; do not silently change the original graph.')
    values = np.exp(-mutual.data**2 / (local[mutual.row] * local[mutual.col]))
    values[mutual.data == 0] = 0
    weighted = sp.csr_matrix((values, (mutual.row, mutual.col)), shape=(n, n))
    weighted.eliminate_zeros()
    if weighted.nnz == 0:
        raise ValueError('No positive mutual-neighbor edges.')
    mst.data[:] = weighted.data.min() / 2
    return weighted.maximum(mst).tocsr()


def prepare_input(raw):
    """Select highly variable genes and assign the day 6 terminal labels."""
    hvg = raw[:, raw.var['highly_variable']]
    obs = raw.obs[['state_info', 'Time_Point', 'palantir_pseudotime']].copy()
    terminal = obs['Time_Point'].astype(str).eq('6.0') & obs['state_info'].isin(TERMINAL_TYPES)
    obs['terminal_state_cluster'] = obs['state_info'].astype(object).where(terminal, 'TBD')
    obs['palantir_pseudotime'] = obs['palantir_pseudotime'].astype(float)
    X = hvg.X
    data = ad.AnnData(X=sp.csr_matrix(X) if sp.issparse(X) else np.asarray(X),
                      obs=obs, var=hvg.var.copy())
    data.obsm['X_pca'] = np.asarray(raw.obsm['X_pca'])
    if 'X_umap' in raw.obsm:
        data.obsm['X_umap'] = np.asarray(raw.obsm['X_umap'])
    return data


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input_data', type=Path,
                        default=HERE / 'data' / 'Complete_LARRY_dataset_adata_preprocessed_barcodes_palantir_mellon.h5ad',
                        help='AnnData produced by preprocess/run_mellon_larry.py')
    parser.add_argument('--output_dir', type=Path, default=HERE / 'results',
                        help='Directory for the two SCOPE output files')
    parser.add_argument('--omit_tail', type=float, default=0)
    parser.add_argument('--alpha', type=float, default=0.99)
    parser.add_argument('--iter_graph', type=int, default=100)
    parser.add_argument('--initial_trees', type=int, default=100)
    parser.add_argument('--trees_per_iteration', type=int, default=50)
    parser.add_argument('--n_neighbors', type=int, default=10)
    args = parser.parse_args()

    if not args.input_data.is_file():
        parser.error(f'Missing {args.input_data}. Run the preprocessing steps in README.md or specify --input_data.')
    data = prepare_input(ad.read_h5ad(args.input_data))
    scope = SCOPE(
        data=data, latent_key='X_pca', use_X=True,
        alpha=args.alpha, omit_tail=args.omit_tail, iter_graph=args.iter_graph,
        initial_trees=args.initial_trees, trees_per_iteration=args.trees_per_iteration,
        n_neighbors=args.n_neighbors,
    )
    scope.prepare_data().initialize_conformal_result()
    # Keep the graph sparse throughout construction for the full LARRY dataset.
    scope.graph = sparse_graph(data.obsm['X_pca'], knn=scope.n_neighbors)
    scope.initialize_classifiers().run_all().save_results(args.output_dir)


if __name__ == '__main__':
    run()
