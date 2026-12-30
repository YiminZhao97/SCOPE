"""Fit PeakVI on the D59 retina peaks and save the coordinates and linked peak estimates."""
import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / 'data'
GENES = ('OTX2', 'PRDM1', 'ATOH7')


def select_peaks(counts, links):
    """Keep open peaks and peaks correlated with the three target genes, in count matrix order."""
    if (counts.shape != (5412, 134694) or not counts.obs_names.is_unique or not counts.var_names.is_unique):
        raise ValueError('Expected the 5,412 D59 cells and 134,694 distinct MACS2 peaks.')
    groups = {}
    for gene in GENES:
        linked = links.loc[(links['gene'] == gene) & (links['cor'] >= 0.1)]
        groups[gene] = linked.sort_values('cor', ascending=False)['peak'].tolist()
    peaks = [p for group in groups.values() for p in group]
    if ([len(groups[g]) for g in GENES] != [12, 5, 12] or len(set(peaks)) != 29
            or not pd.Index(peaks).isin(counts.var_names).all()):
        raise ValueError('Expected 29 distinct linked peaks for OTX2, PRDM1 and ATOH7.')
    n_open = np.asarray((counts.X > 0).sum(axis=0)).ravel()
    accessible = n_open >= int(0.05 * counts.n_obs)
    selected = counts.var_names[accessible | counts.var_names.isin(peaks)]
    if accessible.sum() != 21164 or len(selected) != 21191:
        raise ValueError('Expected 21,164 open peaks and 27 additional linked peaks.')
    return selected, groups


def fit_peakvi(counts, selected, groups, model_dir=None):
    import scvi

    data = ad.AnnData(X=counts[:, selected].X.tocsr(), obs=pd.DataFrame(index=counts.obs_names.copy()),
                      var=pd.DataFrame(index=selected.copy()))
    if model_dir:
        model = scvi.model.PEAKVI.load(str(model_dir), adata=data)
    else:
        scvi.model.PEAKVI.setup_anndata(data)
        model = scvi.model.PEAKVI(data)
        model.train()
    peaks = [p for group in groups.values() for p in group]
    imputed = model.get_normalized_accessibility(region_list=peaks, return_numpy=False)
    result = ad.AnnData(obs=pd.DataFrame(index=data.obs_names.copy()), var=data.var.copy())
    result.obsm['imputed_linked_peaks'] = imputed.loc[data.obs_names, peaks]
    result.obsm['X_peakvi'] = model.get_latent_representation()
    return result


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input_data', type=Path, default=DATA / 'retina_atac.h5ad')
    parser.add_argument('--links', type=Path, default=DATA / 'enhancer_links.csv')
    parser.add_argument('--model_dir', type=Path, help='Use an existing PeakVI model for this peak matrix.')
    parser.add_argument('--output_data', type=Path, default=DATA / 'retina_peakvi_fit.h5ad')
    args = parser.parse_args()
    if args.output_data.resolve() in {args.input_data.resolve(), (DATA / 'retina_peakvi.h5ad').resolve()}:
        parser.error('Choose a separate output file for the PeakVI fit.')
    counts = ad.read_h5ad(args.input_data)
    selected, groups = select_peaks(counts, pd.read_csv(args.links))
    result = fit_peakvi(counts, selected, groups, args.model_dir)
    args.output_data.parent.mkdir(parents=True, exist_ok=True)
    result.write_h5ad(args.output_data, compression='gzip')


if __name__ == '__main__':
    run()
