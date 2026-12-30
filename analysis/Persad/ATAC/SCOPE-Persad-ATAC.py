"""Run SCOPE on 793 linked PeakVI-imputed peaks from the Persad CD34 ATAC dataset."""
import argparse
from pathlib import Path
import sys

import anndata as ad
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from main import SCOPE


def prepare_input(data, shuffle=False):
    if (data.shape != (6386, 793) or data.obsm['imputed_peaks'].shape != data.shape
            or data.obsm['X_PeakVI'].shape != (data.n_obs, 13)):
        raise ValueError('Use the 793-peak output of preprocess/prepare_data.py.')
    # Drop unused categories so TBD does not generate an extra classifier.
    labels = data.obs['terminal_state_cluster'].astype(str)
    if labels.value_counts().to_dict() != {'DC': 252, 'Ery': 655, 'Mono': 513, 'TBD': 4966}:
        raise ValueError('Unexpected initial labels for the Persad ATAC cells.')
    data.obs['terminal_state_cluster'] = labels
    if shuffle:
        permutation = np.random.default_rng(0).permutation(data.n_obs)
        data.obsm['imputed_peaks'] = data.obsm['imputed_peaks'][permutation]
    return data


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input_data', type=Path, default=HERE / 'data' / 'persad_atac_linked793.h5ad')
    parser.add_argument('--output_dir', type=Path)
    parser.add_argument('--shuffle', action='store_true', help='Permute peak rows across cells for the control.')
    parser.add_argument('--alpha', type=float, default=0.7)
    parser.add_argument('--omit_tail', type=float, default=0.15)
    parser.add_argument('--iter_graph', type=int, default=100)
    parser.add_argument('--initial_trees', type=int, default=100)
    parser.add_argument('--trees_per_iteration', type=int, default=10)
    parser.add_argument('--n_neighbors', type=int, default=10)
    args = parser.parse_args()
    if not args.input_data.is_file():
        parser.error(f'Missing {args.input_data}. Run preprocess/prepare_data.py or specify --input_data.')
    output_dir = args.output_dir or HERE / ('results_shuffled_control' if args.shuffle else 'results')

    data = prepare_input(ad.read_h5ad(args.input_data), args.shuffle)
    scope = SCOPE(
        data=data, feature_key='imputed_peaks', latent_key='X_PeakVI',
        alpha=args.alpha, omit_tail=args.omit_tail, iter_graph=args.iter_graph,
        initial_trees=args.initial_trees, trees_per_iteration=args.trees_per_iteration,
        n_neighbors=args.n_neighbors,
    )
    scope.prepare_data().initialize_conformal_result().build_graph()
    scope.initialize_classifiers().run_all().save_results(output_dir)


if __name__ == '__main__':
    run()
