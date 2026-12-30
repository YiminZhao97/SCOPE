"""Select 793 imputed ATAC peaks and align RNA pseudotime by cell ID."""
import argparse
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from anndata.io import read_elem

HERE = Path(__file__).resolve().parents[1]
DATA = HERE / 'data'
RNA = HERE.parent / 'RNA' / 'data' / 'cd34_multiome_rna_palantir_without_cDC_CLP.h5ad'


def prepare_data(peakvi, kept_peaks, rna):
    kept = pd.read_csv(kept_peaks, index_col='peak')
    with h5py.File(peakvi) as f:
        obs, var = read_elem(f['obs']), read_elem(f['var'])
        matrix = f['obsm/imputed_peaks']
        if matrix.shape != (6386, 37461) or matrix.shape != (len(obs), len(var)):
            raise ValueError('Expected the full PeakVI imputation for 6,386 cells and 37,461 peaks.')
        if not var.index.is_unique or not kept.index.is_unique or len(kept) != 793:
            raise ValueError('Expected unique peak IDs and 793 selected peaks.')
        # Preserve the order of the columns in the fitted PeakVI model.
        columns = np.flatnonzero(var.index.isin(kept.index))
        if len(columns) != len(kept):
            raise ValueError('Some selected peaks are absent from the PeakVI output.')
        peaks = var.iloc[columns][['seqnames', 'start', 'end']].join(kept)
        features = matrix[:, columns]
        latent = f['obsm/X_PeakVI'][:]

    with h5py.File(rna) as f:
        metadata = read_elem(f['obs'])
        if (not obs.index.is_unique or not metadata.index.is_unique or
                not obs.index.sort_values().equals(metadata.index.sort_values())):
            raise ValueError('Expected the same 6,386 unique RNA and ATAC cell IDs.')
        umap = f['obsm/X_umap'][:][metadata.index.get_indexer(obs.index)]
        metadata = metadata.loc[obs.index]

    types = obs['celltype'].astype(str)
    if not types.equals(metadata['celltype'].astype(str)):
        raise ValueError('RNA and ATAC cell types differ after matching cell IDs.')
    types = types.replace({'pDC': 'DC'})
    cells = pd.DataFrame(index=obs.index)
    cells['celltype'] = types
    cells['palantir_pseudotime'] = metadata['palantir_pseudotime'].astype(float)
    cells['terminal_state_cluster'] = types.where(types.isin(['DC', 'Ery', 'Mono']), 'TBD')
    data = ad.AnnData(obs=cells, var=peaks)
    data.obsm['imputed_peaks'] = np.asarray(features, dtype=np.float32)
    data.obsm['X_PeakVI'] = np.asarray(latent, dtype=np.float32)
    data.obsm['X_umap'] = np.asarray(umap, dtype=np.float32)
    return data


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input_data', type=Path, default=DATA / 'persad_peakvi.h5ad')
    parser.add_argument('--kept_peaks', type=Path, default=DATA / 'kept_peaks.csv')
    parser.add_argument('--rna_data', type=Path, default=RNA)
    parser.add_argument('--output_data', type=Path, default=DATA / 'persad_atac_linked793.h5ad')
    args = parser.parse_args()
    for path in (args.input_data, args.kept_peaks, args.rna_data):
        if not path.is_file():
            parser.error(f'Missing {path}. Complete steps 1 and 2 for both Persad modalities.')
    data = prepare_data(args.input_data, args.kept_peaks, args.rna_data)
    args.output_data.parent.mkdir(parents=True, exist_ok=True)
    data.write_h5ad(args.output_data)


if __name__ == '__main__':
    run()
