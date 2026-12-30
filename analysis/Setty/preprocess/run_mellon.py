"""Estimate Mellon density from the Setty diffusion coordinates."""
import argparse
from pathlib import Path

import anndata as ad
import mellon
import numpy as np

DATA = Path(__file__).resolve().parents[1] / 'data'


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input_data', type=Path,
                        default=DATA / 'data_palantir_pseudotime_leiden_clustering.h5ad')
    parser.add_argument('--output_data', type=Path,
                        default=DATA / 'data_palantir_pseudotime_leiden_clustering_mellon.h5ad')
    args = parser.parse_args()
    if not args.input_data.is_file():
        parser.error(f'Missing {args.input_data}. Run run_leiden_palantir.py first or specify --input_data.')

    data = ad.read_h5ad(args.input_data)
    log_density = mellon.DensityEstimator().fit_predict(data.obsm['DM_EigenVectors'])
    data.obs['mellon_log_density'] = log_density
    data.obs['mellon_log_density_clipped'] = np.clip(log_density, *np.quantile(log_density, [0.05, 1]))
    args.output_data.parent.mkdir(parents=True, exist_ok=True)
    data.write_h5ad(args.output_data)


if __name__ == '__main__':
    run()
