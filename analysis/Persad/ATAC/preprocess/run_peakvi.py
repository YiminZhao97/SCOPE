"""Fit PeakVI on the Persad ATAC counts and impute all 37,461 training peaks."""
import argparse
from pathlib import Path

import anndata as ad
import numpy as np

DATA = Path(__file__).resolve().parents[1] / 'data'


def training_data(data):
    if data.shape != (6881, 246113) or not data.var_names.is_unique or not data.obs_names.is_unique:
        raise ValueError('Expected 6,881 cells and 246,113 peaks with unique IDs.')
    peaks = data.var[['nearestGene', 'peakType']].copy()
    peaks.index.name = 'peak'
    peaks['n_cells_open'] = np.asarray((data.X > 0).sum(axis=0)).ravel()
    peaks['pass_count'] = peaks['n_cells_open'] >= int(0.05 * data.n_obs)
    # Retain non-promoter GATA2 regions during training, including nine below the cutoff.
    gata2 = (peaks['nearestGene'] == 'GATA2') & (peaks['peakType'] != 'Promoter')
    keep = peaks['pass_count'] | gata2
    if peaks['pass_count'].sum() != 37452 or keep.sum() != 37461:
        raise ValueError('Expected 37,452 accessible peaks and nine additional GATA2 regions.')
    counts = ad.AnnData(X=data.X[:, keep.to_numpy()], obs=data.obs[['celltype']].copy(),
                        var=data.var.loc[keep, ['seqnames', 'start', 'end']].copy())
    return counts, peaks


def impute(counts, output_dir, model_dir=None):
    import scvi

    if model_dir is None:
        scvi.model.PEAKVI.setup_anndata(counts)
        model = scvi.model.PEAKVI(counts)
        model.train()
        model.save(str(output_dir / 'peakvi_model'), overwrite=True)
    else:
        model = scvi.model.PEAKVI.load(str(model_dir), adata=counts)
    accessibility = model.get_normalized_accessibility(return_numpy=True)
    latent = model.get_latent_representation()
    keep = ~counts.obs['celltype'].isin(['CLP', 'cDC'])
    output = ad.AnnData(obs=counts.obs.loc[keep, ['celltype']].copy(), var=counts.var.copy())
    output.obsm['imputed_peaks'] = accessibility[keep.to_numpy()]
    output.obsm['X_PeakVI'] = latent[keep.to_numpy()]
    if output.shape != (6386, 37461) or output.obsm['X_PeakVI'].shape[1] != 13:
        raise ValueError('Unexpected PeakVI dimensions after removing CLP and cDC cells.')
    return output


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input_data', type=Path, default=DATA / 'cd34_multiome_atac.h5ad')
    parser.add_argument('--output_dir', type=Path, default=DATA)
    parser.add_argument('--model_dir', type=Path, help='Load an existing PeakVI model for these counts.')
    args = parser.parse_args()
    if not args.input_data.is_file():
        parser.error(f'Missing {args.input_data}. Download the SEACells ATAC counts or specify --input_data.')

    counts, peaks = training_data(ad.read_h5ad(args.input_data))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    peaks.to_csv(args.output_dir / 'peak_accessibility.csv')
    result = impute(counts, args.output_dir, args.model_dir)
    result.write_h5ad(args.output_dir / 'persad_peakvi.h5ad')


if __name__ == '__main__':
    run()
