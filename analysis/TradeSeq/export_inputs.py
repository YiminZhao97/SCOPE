"""Export Mono–Ery branchpoint counts for tradeSeq and HVG means for Fig. 4e."""
import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.io import mmwrite
from scipy.sparse import csc_matrix

HERE = Path(__file__).resolve().parent
SETTY = HERE.parent / 'Setty'
PERSAD = HERE.parent / 'Persad' / 'RNA'
FATE_COLUMNS = {
    'setty': ['Ery', 'Mono'],
    'persad': ['cd34_multiome_rep2#CTTCGCGTCAGCATTA-1', 'cd34_multiome_rep2#TTTCCTGAGCTGTAAC-1'],
}


def export(dataset, h5ad, branchpoint, output_dir):
    data = ad.read_h5ad(h5ad)
    cells = pd.read_csv(branchpoint, index_col='cell', float_precision='round_trip')
    if cells.empty or not (cells.index.is_unique and data.obs_names.is_unique and data.var_names.is_unique):
        raise ValueError(f'{dataset}: expected a nonempty branchpoint and unique cell and gene IDs.')
    if not cells.index.isin(data.obs_names).all():
        raise ValueError(f'{dataset}: some branchpoint cells are missing from {h5ad}.')

    # Preserve the branchpoint CSV order because fitGAM samples lineages in cell order.
    subset = data[cells.index]
    fates = subset.obsm['palantir_fate_probabilities'].loc[:, FATE_COLUMNS[dataset]]
    table = fates.set_axis(['Ery', 'Mono'], axis=1).assign(pseudotime=subset.obs['palantir_pseudotime'])
    if not np.isfinite(table).all(axis=None) or (fates < 0).any(axis=None) or (fates.sum(axis=1) <= 0).any():
        raise ValueError(f'{dataset}: invalid pseudotime or lineage weights.')
    expected = cells[['fate_Ery', 'fate_Mono', 'palantir_pseudotime']]
    if not np.allclose(table, expected, rtol=1e-6, atol=1e-8):
        raise ValueError(f'{dataset}: branchpoint probabilities or pseudotime do not match {h5ad}.')

    counts = csc_matrix(subset.layers['counts'].T)
    if not np.isfinite(counts.data).all() or (counts.data < 0).any() or (counts.data % 1 != 0).any():
        raise ValueError(f'{dataset}: expected raw counts in layers["counts"].')

    # The Fig. 4e comparison uses imputed expression on the original count scale.
    genes = data.var_names[data.var['highly_variable'].to_numpy()]
    values = np.asarray(subset.obsm['imputed_hvg'])
    ery = (table.Ery > table.Mono).to_numpy()
    mono = (table.Mono > table.Ery).to_numpy()
    if not (ery.any() and mono.any()) or not np.isfinite(values).all():
        raise ValueError(f'{dataset}: expected finite HVG values and cells biased toward each fate.')
    # Retain both means at full precision for the log2 ratio in plot_results.py.
    means = pd.DataFrame({'Ery': values[ery].mean(axis=0).astype(float),
                          'Mono': values[mono].mean(axis=0).astype(float)}, index=genes)

    folder = output_dir / 'tradeseq' / dataset
    folder.mkdir(parents=True, exist_ok=True)
    mmwrite(folder / 'counts.mtx', counts)
    (folder / 'genes.txt').write_text(''.join(f'{gene}\n' for gene in data.var_names))
    table.to_csv(folder / 'cells.csv', index_label='cell')
    means.to_csv(folder / 'hvg_means.csv', index_label='gene')
    print(f'{dataset}: {counts.shape[1]} cells, {counts.shape[0]} genes, {len(genes)} HVGs')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--setty_data', type=Path,
                        default=SETTY / 'data' / 'data_palantir_pseudotime_leiden_clustering_mellon_vae.h5ad')
    parser.add_argument('--persad_data', type=Path,
                        default=PERSAD / 'data' / 'cd34_multiome_rna_palantir_without_cDC_CLP_vae.h5ad')
    parser.add_argument('--setty_cells', type=Path, default=SETTY / 'results/tables/branchpoint_cells.csv')
    parser.add_argument('--persad_cells', type=Path, default=PERSAD / 'results/tables/branchpoint_cells.csv')
    parser.add_argument('--output_dir', type=Path, default=HERE / 'results')
    args = parser.parse_args()
    for path in (args.setty_data, args.persad_data, args.setty_cells, args.persad_cells):
        if not path.is_file():
            parser.error(f'Missing {path}. Complete the Setty and Persad RNA workflows first.')
    export('setty', args.setty_data, args.setty_cells, args.output_dir)
    export('persad', args.persad_data, args.persad_cells, args.output_dir)


if __name__ == '__main__':
    main()
