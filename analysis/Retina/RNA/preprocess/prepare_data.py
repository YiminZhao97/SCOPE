"""Prepare the Wohlschlegel D59 RNA input for SCOPE."""
import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / 'data'


def verify_expression(source, counts_path):
    """Reconstruct the expression matrix and HVG selection from the D59 GEO counts."""
    import scanpy as sc

    # The original gene symbols include duplicates. Use unique Ensembl IDs for matching.
    counts = sc.read_10x_h5(counts_path, gex_only=True)
    counts.var_names = counts.var['gene_ids'].astype(str)
    genes = pd.Index(source.uns['normalization_gene_ids'])
    if (len(genes) != 23519 or not genes.is_unique or not counts.var_names.is_unique
            or not counts.obs_names.is_unique or not genes.isin(counts.var_names).all()
            or not source.obs_names.isin(counts.obs_names).all()):
        raise ValueError('Expected the D59 RNA barcodes and Ensembl gene IDs from GSM7864384.')
    counts = counts[source.obs_names, genes].copy()
    sc.pp.normalize_total(counts, target_sum=None)
    counts.X.data = np.log2(counts.X.data + 0.1) - np.log2(0.1)
    sc.pp.highly_variable_genes(counts, flavor='cell_ranger', n_top_genes=2500)
    hvgs = counts.var_names[counts.var['highly_variable']]
    if not hvgs.equals(pd.Index(source.var['gene_ids'])):
        raise ValueError('The selected HVGs or their order differ from the supplied RNA input.')
    diff = counts[:, hvgs].X - source.X
    error = np.max(np.abs(diff.data), initial=0.0)
    if not np.isfinite(error) or error > 1e-6:
        raise ValueError(f'Expression differs from the supplied RNA input by up to {error:g}.')
    print(f'All {len(hvgs):,} HVGs match in order. Maximum absolute expression difference = {error:g}.')


def prepare_data(source):
    """Remove MuG and BIP cells while preserving gene order and the supplied coordinates."""
    types = source.obs['BIP.type'].astype(str)
    if (source.shape != (5412, 2500) or not source.obs_names.is_unique or not source.var_names.is_unique
            or (types == 'MuG').sum() != 321 or (types == 'BIP').sum() != 16):
        raise ValueError('Use the supplied D59 RNA input before cell filtering.')
    keep = ~types.isin(['MuG', 'BIP'])
    obs = types.loc[keep].to_frame()
    # The SCOPE API expects this field name. The source column is specifically "pseudotime".
    obs['palantir_pseudotime'] = source.obs.loc[keep, 'pseudotime'].astype(float)
    if not np.isfinite(obs['palantir_pseudotime']).all():
        raise ValueError('Every retained cell needs a finite pseudotime.')
    types = types.loc[keep]
    obs['terminal_state_cluster'] = types.where(types.isin(['CON', 'HRZ', 'RGC']), 'TBD')

    rows = keep.to_numpy()
    data = ad.AnnData(X=source.X[rows].tocsr(), obs=obs, var=pd.DataFrame(index=source.var_names.copy()))
    data.obsm['X_pca'] = source.obsm['X_pca'][rows]
    data.obsm['X_umap'] = source.obsm['X_umap'][rows]
    return data


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input_data', type=Path, default=DATA / 'retina_rna.h5ad')
    parser.add_argument('--output_data', type=Path, default=DATA / 'retina_rna_scope.h5ad')
    parser.add_argument('--geo_counts', type=Path, help='Optionally verify expression against the GSM7864384 H5 file.')
    args = parser.parse_args()
    if any(p is not None and p.resolve() == args.output_data.resolve() for p in (args.input_data, args.geo_counts)):
        parser.error('Choose an output path distinct from the input files.')
    for path in (args.input_data, args.geo_counts):
        if path is not None and not path.is_file():
            parser.error(f'Missing {path}. See the Retina RNA README for the inputs.')

    source = ad.read_h5ad(args.input_data)
    if args.geo_counts is not None:
        verify_expression(source, args.geo_counts)
    data = prepare_data(source)
    args.output_data.parent.mkdir(parents=True, exist_ok=True)
    data.write_h5ad(args.output_data, compression='gzip')
    print(f'Wrote {data.n_obs:,} cells and {data.n_vars:,} genes to {args.output_data}.')


if __name__ == '__main__':
    run()
