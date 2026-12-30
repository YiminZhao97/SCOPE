"""Filter Persad RNA cells for the VAE, preserving the supplied HVG mask."""
import argparse
from pathlib import Path

import anndata as ad

DATA = Path(__file__).resolve().parents[1] / 'data'
INPUT = DATA / 'cd34_multiome_rna_palantir.h5ad'
OUTPUT = DATA / 'cd34_multiome_rna_palantir_without_cDC_CLP.h5ad'


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input_data', type=Path, default=INPUT)
    parser.add_argument('--output_data', type=Path, default=OUTPUT)
    args = parser.parse_args()
    if not args.input_data.is_file():
        parser.error(f'Missing {args.input_data}. Run run_palantir.py first or specify --input_data.')

    data = ad.read_h5ad(args.input_data)
    keep = ~data.obs['celltype'].isin(['CLP', 'cDC'])
    filtered = data[keep].copy()
    if filtered.n_obs != 6386 or (filtered.obs['celltype'] == 'pDC').sum() != 252:
        parser.error('Expected 6,386 cells including 252 pDC cells after removing CLP and cDC.')
    args.output_data.parent.mkdir(parents=True, exist_ok=True)
    filtered.write_h5ad(args.output_data)


if __name__ == '__main__':
    run()
