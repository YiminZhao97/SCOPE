"""Run SCOPE on 21,165 ATAC features from the Wohlschlegel D59 retina dataset."""
import argparse
from pathlib import Path
import sys

import anndata as ad

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from main import SCOPE


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input_data', type=Path, default=HERE / 'data' / 'retina_atac_scope.h5ad')
    parser.add_argument('--output_dir', type=Path, default=HERE / 'results')
    parser.add_argument('--alpha', type=float, default=0.99)
    parser.add_argument('--omit_tail', type=float, default=0.0)
    parser.add_argument('--iter_graph', type=int, default=100)
    parser.add_argument('--initial_trees', type=int, default=100)
    parser.add_argument('--trees_per_iteration', type=int, default=10)
    parser.add_argument('--n_neighbors', type=int, default=10)
    args = parser.parse_args()
    if not args.input_data.is_file():
        parser.error(f'Missing {args.input_data}. Run preprocess/prepare_data.py or specify --input_data.')

    data = ad.read_h5ad(args.input_data)
    if data.shape != (5075, 21165) or data.X is None or data.obsm['X_peakvi'].shape != (5075, 12):
        parser.error('Expected 5,075 cells, 21,165 ATAC features and 12 PeakVI dimensions from preprocess/prepare_data.py.')
    # Convert the categorical labels to strings so TBD does not become a fourth classifier.
    labels = data.obs['terminal_state_cluster'].astype(str)
    if labels.value_counts().to_dict() != {'CON': 239, 'HRZ': 544, 'RGC': 1546, 'TBD': 2746}:
        parser.error('Unexpected initial labels for the Retina ATAC cells.')
    data.obs['terminal_state_cluster'] = labels

    scope = SCOPE(
        data=data, latent_key='X_peakvi', use_X=True,
        alpha=args.alpha, omit_tail=args.omit_tail, iter_graph=args.iter_graph,
        initial_trees=args.initial_trees, trees_per_iteration=args.trees_per_iteration,
        n_neighbors=args.n_neighbors,
    )
    scope.prepare_data().initialize_conformal_result().build_graph()
    scope.initialize_classifiers().run_all().save_results(args.output_dir)


if __name__ == '__main__':
    run()
