"""Compute the Mellon densities for Persad RNA branchpoints or the full ATAC cohort."""
import argparse
from pathlib import Path

import anndata as ad
import mellon
import numpy as np
import palantir
import scanpy as sc

DATA = Path(__file__).resolve().parents[1] / 'data'
INPUT = DATA / 'cd34_multiome_rna_palantir.h5ad'
OUTPUT = DATA / 'rna_mellon_density.csv'
ATAC_OUTPUT = DATA / 'cd34_multiome_rna_palantir_mellon.h5ad'


def density_input(source):
    """Recompute the PCA for density estimation on all cells, then exclude CLP."""
    # Keep the supplied HVG mask, PCA and pseudotime of the SCOPE input intact.
    data = ad.AnnData(X=source.X, obs=source.obs[['celltype']].copy(),
                      var=source.var.iloc[:, :0].copy())
    sc.pp.highly_variable_genes(data, n_top_genes=2000, flavor='seurat')
    sc.tl.pca(data, n_comps=50, use_highly_variable=True, svd_solver='arpack')
    return data[data.obs['celltype'] != 'CLP'].copy()


def estimate_density(data):
    palantir.utils.run_diffusion_maps(data, pca_key='X_pca', n_components=20)
    density = mellon.DensityEstimator().fit_predict(data.obsm['DM_EigenVectors'])
    data.obs['mellon_log_density'] = np.asarray(density)


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input_data', type=Path, default=INPUT,
                        help='Unfiltered RNA H5AD from run_palantir.py')
    parser.add_argument('--output_data', type=Path, help='RNA density CSV or, with --for_atac, ATAC input H5AD')
    parser.add_argument('--for_atac', action='store_true',
                        help='Use all cells and the original 30 PCs for ATAC preprocessing')
    args = parser.parse_args()
    output = args.output_data or (ATAC_OUTPUT if args.for_atac else OUTPUT)
    if not args.input_data.is_file():
        parser.error(f'Missing {args.input_data}. Run run_palantir.py first or specify --input_data.')
    supplied = DATA.parent / 'downstream_analysis' / 'persad_mellon_density.csv'
    if output.resolve() in (args.input_data.resolve(), supplied.resolve()):
        parser.error('Use a separate output path to preserve the inputs.')

    source = ad.read_h5ad(args.input_data)
    if (source.n_obs != 6881 or not source.obs_names.is_unique
            or (source.obs['celltype'] == 'CLP').sum() != 369
            or (source.obs['celltype'] == 'cDC').sum() != 126 or source.obsm['X_pca'].shape[1] != 30):
        parser.error('Expected all 6,881 Palantir cells, including CLP and cDC, with 30 PCs.')
    data = source if args.for_atac else density_input(source)
    estimate_density(data)
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.for_atac:
        density = data.obs['mellon_log_density']
        data.obs['mellon_log_density_clipped'] = np.clip(density, *np.quantile(density, [0.05, 1]))
        data.write_h5ad(output)
    else:
        data.obs[['mellon_log_density']].to_csv(output, index_label='cell')


if __name__ == '__main__':
    run()
