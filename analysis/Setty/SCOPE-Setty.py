"""Run SCOPE on the Setty bone marrow dataset."""
import argparse
from pathlib import Path
import sys

import anndata as ad
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from main import SCOPE


def prepare_input(source):
    """Keep the gene order of the imputed HVGs and exclude unused label categories."""
    genes = source.var_names[source.var['highly_variable'].to_numpy()]
    obs = pd.DataFrame(index=source.obs_names.copy())
    obs['palantir_pseudotime'] = source.obs['palantir_pseudotime'].astype(float).to_numpy()
    obs['terminal_state_cluster'] = source.obs['cluster'].astype(str).to_numpy()
    data = ad.AnnData(obs=obs, var=pd.DataFrame(index=genes.copy()))
    features = np.asarray(source.obsm['imputed_hvg'], dtype=np.float32)
    if features.shape != data.shape:
        raise ValueError('imputed_hvg must contain one column per highly variable gene.')
    data.obsm['imputed_hvg'] = features
    data.obsm['vae_latent_space'] = np.asarray(source.obsm['vae_latent_space'], dtype=np.float32)
    return data


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input_data', type=Path,
                        default=HERE / 'data' / 'data_palantir_pseudotime_leiden_clustering_mellon_vae.h5ad',
                        help='AnnData produced by preprocess/run_vae.py')
    parser.add_argument('--output_dir', type=Path, default=HERE / 'results')
    parser.add_argument('--alpha', type=float, default=0.05)
    parser.add_argument('--omit_tail', type=float, default=0.04)
    parser.add_argument('--iter_graph', type=int, default=100)
    parser.add_argument('--initial_trees', type=int, default=100)
    parser.add_argument('--trees_per_iteration', type=int, default=10)
    parser.add_argument('--n_neighbors', type=int, default=10)
    args = parser.parse_args()
    if not args.input_data.is_file():
        parser.error(f'Missing {args.input_data}. Run preprocessing or specify --input_data.')

    data = prepare_input(ad.read_h5ad(args.input_data))
    scope = SCOPE(
        data=data, feature_key='imputed_hvg', latent_key='vae_latent_space',
        alpha=args.alpha, omit_tail=args.omit_tail, iter_graph=args.iter_graph,
        initial_trees=args.initial_trees, trees_per_iteration=args.trees_per_iteration,
        n_neighbors=args.n_neighbors,
    )
    scope.prepare_data().initialize_conformal_result().build_graph()
    scope.initialize_classifiers().run_all().save_results(args.output_dir)


if __name__ == '__main__':
    run()
