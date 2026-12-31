"""Build the D59 SCOPE ATAC matrix from counts and three sums of imputed accessibility."""
import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack

from run_peakvi import DATA, select_peaks


def prepare_data(counts, peakvi, links):
    selected, groups = select_peaks(counts, links)
    if not selected.equals(peakvi.var_names):
        raise ValueError('PeakVI training peaks differ from the selected peak IDs or order.')
    if not peakvi.obs_names.is_unique or not counts.obs_names.sort_values().equals(peakvi.obs_names.sort_values()):
        raise ValueError('The ATAC counts and PeakVI output must contain the same unique cell IDs.')
    peakvi = peakvi[counts.obs_names]
    imputed = peakvi.obsm['imputed_linked_peaks']
    linked = [p for group in groups.values() for p in group]
    if not imputed.columns.is_unique or set(imputed.columns) != set(linked):
        raise ValueError('The PeakVI file must contain imputed accessibility for all 29 linked peaks.')

    # Each sum follows decreasing correlation order, with single-precision accumulation.
    enhancers = pd.DataFrame(index=counts.obs_names)
    for gene, peaks in groups.items():
        values = np.asfortranarray(imputed[peaks].to_numpy(dtype=np.float32))
        enhancers[f'enhancer_{gene}'] = values.sum(axis=1)

    # Fig. 5k displays all 5,412 cells, including the background cells excluded from SCOPE.
    umap = pd.DataFrame(counts.obsm['X_umap'], index=counts.obs_names, columns=['umap1', 'umap2'])
    umap['BIP.type'] = counts.obs['BIP.type']
    umap['enhancer_PRDM1'] = enhancers['enhancer_PRDM1']

    # The remaining 21,162 features are observed counts.
    remaining = selected[~selected.isin(linked)]
    features = remaining.append(enhancers.columns)
    types = counts.obs['BIP.type'].astype(str)
    keep = ~types.isin(['MuG', 'BIP'])
    types = types[keep]
    obs = types.to_frame()
    # Both Retina modalities use the ATAC-derived 'pseudotime' stored in the paired RNA file.
    if 'pseudotime' in counts.obs:
        obs['palantir_pseudotime'] = counts.obs.loc[keep, 'pseudotime'].astype(float)
    else:
        rna = ad.read_h5ad(DATA.parents[1] / 'RNA' / 'data' / 'retina_rna.h5ad')
        if not rna.obs_names.is_unique or not obs.index.isin(rna.obs_names).all():
            raise ValueError('Each retained ATAC barcode must match exactly one Retina RNA cell.')
        obs['palantir_pseudotime'] = rna.obs.loc[obs.index, 'pseudotime'].astype(float)
    obs['terminal_state_cluster'] = types.where(types.isin(['CON', 'HRZ', 'RGC']), 'TBD')
    rows = keep.to_numpy()
    matrix = hstack([counts[rows, remaining].X, csr_matrix(enhancers.loc[keep].to_numpy())], format='csr')
    data = ad.AnnData(X=matrix, obs=obs, var=pd.DataFrame(index=features))
    data.obsm['X_peakvi'] = np.asarray(peakvi.obsm['X_peakvi'][rows], dtype=np.float32)
    data.obsm['X_umap'] = counts.obsm['X_umap'][rows]
    if (data.shape != (5075, 21165) or data.obsm['X_peakvi'].shape[1] != 12
            or not np.isfinite(obs['palantir_pseudotime']).all()):
        raise ValueError('Check D59 cell filtering, PeakVI dimensions and ATAC pseudotime.')
    return data, umap


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input_data', type=Path, default=DATA / 'retina_atac.h5ad')
    parser.add_argument('--peakvi_data', type=Path, default=DATA / 'retina_peakvi.h5ad')
    parser.add_argument('--links', type=Path, default=DATA / 'enhancer_links.csv')
    parser.add_argument('--output_dir', type=Path, default=DATA)
    args = parser.parse_args()
    for path in [args.input_data, args.peakvi_data, args.links]:
        if not path.is_file():
            parser.error(f'Missing {path}. See the Retina ATAC README for the inputs.')
    data, umap = prepare_data(ad.read_h5ad(args.input_data), ad.read_h5ad(args.peakvi_data),
                              pd.read_csv(args.links))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data.write_h5ad(args.output_dir / 'retina_atac_scope.h5ad', compression='gzip')
    umap.rename_axis('barcode').to_csv(args.output_dir / 'atac_umap.csv')
    print(f'Prepared {data.n_obs:,} cells and {data.n_vars:,} ATAC features.')


if __name__ == '__main__':
    run()
