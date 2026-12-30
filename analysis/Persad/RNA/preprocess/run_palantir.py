"""Compute Palantir pseudotime for all Persad CD34 RNA cells before filtering."""
import argparse
from pathlib import Path

import palantir
import scanpy as sc

DATA = Path(__file__).resolve().parents[1] / 'data'
INPUT = DATA / 'cd34_multiome_rna.h5ad'
OUTPUT = DATA / 'cd34_multiome_rna_palantir.h5ad'
START_CELL = 'cd34_multiome_rep2#TGTGGCGGTAGGATTT-1'
# Keep the terminal cell IDs as the Palantir fate-probability column names.
TERMINALS = [
    'cd34_multiome_rep1#GCACATTAGTTGTCAA-1',  # cDC
    'cd34_multiome_rep2#AAACGTACACCTGCCT-1',  # CLP
    'cd34_multiome_rep2#ATTTAGCCAATATACC-1',  # pDC
    'cd34_multiome_rep2#GTACGTAGTTGTAAAC-1',  # Mega
    'cd34_multiome_rep2#CTTCGCGTCAGCATTA-1',  # Ery
    'cd34_multiome_rep2#TTTCCTGAGCTGTAAC-1',  # Mono
]


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input_data', type=Path, default=INPUT)
    parser.add_argument('--output_data', type=Path, default=OUTPUT)
    args = parser.parse_args()
    if not args.input_data.is_file():
        parser.error(f'Missing {args.input_data}. See analysis/Persad/RNA/README.md for the counts file.')

    data = sc.read_h5ad(args.input_data)
    data.layers['counts'] = data.X.copy()
    sc.pp.normalize_total(data)
    sc.pp.log1p(data)
    sc.tl.pca(data, n_comps=30, use_highly_variable=True, svd_solver='arpack')
    palantir.utils.run_diffusion_maps(data, n_components=10)
    palantir.utils.determine_multiscale_space(data)
    palantir.core.run_palantir(data, START_CELL, terminal_states=TERMINALS)
    args.output_data.parent.mkdir(parents=True, exist_ok=True)
    data.write_h5ad(args.output_data)


if __name__ == '__main__':
    run()
