"""Read paired Retina SCOPE results and compute the Fig. 5 statistics."""
from pathlib import Path
import pickle
import subprocess
from tempfile import TemporaryDirectory

from anndata.io import read_elem
import h5py
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

HERE = Path(__file__).resolve().parent
BINS = [(37, 39), (31, 36), (25, 30), (19, 24), (13, 18), (7, 12), (1, 6)]
FATE = 'CON'
RNA_C, ATAC_C = '#f05144', '#497cbf'
PRIMED_C, NOT_PRIMED_C = '#7276b8', '#e79f89'
CELL_COLOURS = {'CON': '#9590ff', 'HRZ': '#00bf7d', 'MPC': '#f8766d', 'Npre': '#d89000', 'RGC': '#ff62bc',
                'cyNpre': '#00bfc4'}
DIFF_COLOURS = ['#a0281e', '#c48464', '#eae4bd', '#7f7a96', '#292970']


def load_run(path):
    """Load a single modality. Bars use 1-based rounds and importance curves use SCOPE's 0-based index."""
    with (path / 'conformal_result.pkl').open('rb') as handle:
        result = pickle.load(handle)
    sets = result['prediction_set']['prediction_set']
    size = result['size']['prediction_set_size'].astype(int)
    with h5py.File(path / 'data_complete_results.h5ad') as f:
        obs = read_elem(f['obs'])
        var_names = read_elem(f['var']).index
        importance = {i: read_elem(f['varm'][f'feature_importance_hvg_iter_{i}'])[FATE] for i in range(39)}
        umap = pd.DataFrame(f['obsm/X_umap'][:], index=obs.index, columns=['umap1', 'umap2'])
    tbd = obs.index[obs['terminal_state_cluster'] == 'TBD']
    if (not obs.index.is_unique or not var_names.is_unique or len(tbd) != 2746
            or not size.index.sort_values().equals(tbd.sort_values())
            or not sets.index.sort_values().equals(tbd.sort_values())
            or not np.array_equal(sets.loc[size.index].map(len), size)):
        raise ValueError(f'Prediction sets and RNA or ATAC cell IDs disagree in {path}.')
    iteration = obs.loc[size.index, 'iteration_recruited'].astype(int) + 1
    if set(iteration) != set(range(1, 40)):
        raise ValueError(f'Expected 39 recruitment iterations in {path}.')
    return dict(size=size, sets=sets, iteration=iteration, cell_type=obs['BIP.type'].astype(str),
                importance=pd.DataFrame(importance, index=var_names), var_names=var_names, umap=umap)


def paired_inputs(rna_dir, atac_dir, coords_path, magic_path):
    """Match cells by barcode, keeping each modality's own recruitment order."""
    rna, atac = load_run(rna_dir), load_run(atac_dir)
    coords = pd.read_csv(coords_path, index_col='barcode')
    magic = pd.read_csv(magic_path, index_col='barcode', float_precision='round_trip')['PRDM1_MAGIC']
    ids = atac['cell_type'].index
    if (len(ids) != 5075 or not rna['cell_type'].sort_index().equals(atac['cell_type'].sort_index())
            or not rna['size'].index.sort_values().equals(atac['size'].index.sort_values())
            or not ids.sort_values().equals(magic.index.sort_values()) or not coords.index.is_unique
            or not ids.isin(coords.index).all() or len(coords) != 5412):
        raise ValueError('Expected paired RNA and ATAC cells and matching UMAP and PRDM1 data.')
    if not coords.loc[ids, 'BIP.type'].equals(atac['cell_type']):
        raise ValueError('Check cell type annotations in the ATAC UMAP and SCOPE run.')
    if not np.array_equal(coords.loc[ids, ['umap1', 'umap2']].to_numpy(dtype=np.float32), atac['umap'].values):
        raise ValueError('UMAP coordinates differ from the ATAC run.')
    atac['umap'] = coords.loc[ids, ['umap1', 'umap2']]
    return {'RNA': rna, 'ATAC': atac}, coords, magic


def bin_means(run):
    out = {}
    for lo, hi in BINS:
        mask = (run['iteration'] >= lo) & (run['iteration'] <= hi)
        out[f'{lo}-{hi}'] = float(run['size'][mask].mean())
    return pd.Series(out)


def bin_iqr(run):
    per_iteration = pd.DataFrame({'size': run['size'], 'it': run['iteration']}).groupby('it')['size'].mean()
    return pd.DataFrame([per_iteration.loc[lo:hi].quantile([0.25, 0.75]).values for lo, hi in BINS],
                        index=[f'{lo}-{hi}' for lo, hi in BINS], columns=['q25', 'q75'])


def composition(run):
    """Share of each cell type per bin, in the run's recruitment order."""
    types = run['cell_type'].loc[run['size'].index]
    rows = {}
    for lo, hi in BINS:
        mask = (run['iteration'] >= lo) & (run['iteration'] <= hi)
        rows[f'{lo}-{hi}'] = types[mask].value_counts(normalize=True)
    return pd.DataFrame(rows).T.fillna(0.0)


def smoothed_difference(rna, atac, k=30):
    """RNA minus ATAC set size, averaged over 30 unlabelled ATAC UMAP neighbours including self."""
    cells = rna['size'].index
    diff = (rna['size'] - atac['size'].loc[cells]).astype(float)
    coords = atac['umap'].loc[cells].values
    index = NearestNeighbors(n_neighbors=k).fit(coords).kneighbors(coords, return_distance=False)
    return diff, pd.Series(diff.values[index].mean(axis=1), index=cells)


def prdm1_values(rna, coords, magic):
    """Scale MAGIC over the RNA analysis cells and PeakVI over the full D59 cohort."""
    sets = rna['sets']
    types = rna['cell_type']
    coloured = sets.index[sets.map(lambda s: FATE in s)].union(types.index[types == FATE])
    values = coords[['umap1', 'umap2']].copy()
    for column, signal in [('PRDM1_RNA_norm', magic), ('PRDM1_peaks_norm', coords['enhancer_PRDM1'])]:
        span = signal.max() - signal.min()
        if not np.isfinite(signal).all() or span <= 0:
            raise ValueError(f'Invalid PRDM1 values in {column}.')
        values[column] = (signal - signal.min()) / span
    return values, coloured


def tf_features(runs, pairs_path, links_path):
    """Match individual peaks and audit the two merged features against the cone peak list."""
    pairs = pd.read_csv(pairs_path)
    genes, features = runs['RNA']['var_names'], runs['ATAC']['var_names']
    pairs = pairs.loc[pairs['gene'].isin(genes)]
    if pairs.duplicated(['gene', 'peak']).any():
        raise ValueError('Duplicate cone peak–gene pairs.')
    singles = pairs.loc[pairs['peak'].isin(features)]
    mapping = singles.groupby('gene')['peak'].apply(list).to_dict()
    if len(mapping) != 17:
        raise ValueError('Expected 17 TFs linked to individual ATAC features.')
    # The Fig. 5l screen uses the merged PRDM1 feature. OTX2 is evaluated separately.
    links = pd.read_csv(links_path)
    audit = []
    for gene in ('PRDM1', 'OTX2'):
        merged = set(links.loc[(links.gene == gene) & (links.cor >= 0.1), 'peak'])
        cone = set(pairs.loc[pairs.gene == gene, 'peak'])
        feature = f'enhancer_{gene}'
        if gene in mapping or feature not in features or not cone or not cone.issubset(merged):
            raise ValueError(f'Check the merged {gene} feature and its cone links.')
        for peak in sorted(merged):
            audit.append(dict(tf=gene, feature=feature, peak=peak, in_cone_pairs=peak in cone,
                              in_fig5l=gene == 'PRDM1'))
        mapping[gene] = [feature]
    return dict(sorted(mapping.items())), pd.DataFrame(audit)


def trajectories(runs, mapping):
    """Mean CON importance over each TF's matched features at every iteration."""
    rows = []
    for modality, run in runs.items():
        for tf, peaks in mapping.items():
            features = [tf] if modality == 'RNA' else peaks
            trace = run['importance'].loc[features]
            if trace.isna().any().any():
                raise ValueError(f'Missing {modality} feature importance for {tf}.')
            values = trace.mean(axis=0)
            rows.extend((modality, tf, int(i), float(v)) for i, v in values.items())
    return pd.DataFrame(rows, columns=['modality', 'tf', 'iteration', 'value'])


def ufit(traj, rscript):
    """Fit separate unimodal trajectories for the gene and its linked ATAC features."""
    with TemporaryDirectory() as tmp:
        source, target = Path(tmp) / 'in.csv', Path(tmp) / 'fits.csv'
        traj.to_csv(source, index=False)
        subprocess.run([rscript, str(HERE / 'ufit_modes.R'), str(source), str(target)], check=True)
        curves = pd.read_csv(target)
    fitted = traj.merge(curves, how='left', on=['modality', 'tf', 'iteration'], validate='one_to_one')
    modes = fitted[['modality', 'tf', 'mode']].drop_duplicates()
    wide = modes.pivot(index='tf', columns='modality', values='mode')
    wide = wide.rename(columns={'RNA': 'gene_apex', 'ATAC': 'enhancer_apex'}).reset_index()
    wide['lead'] = wide['enhancer_apex'] - wide['gene_apex']
    wide['primed'] = (wide['lead'] > 1).astype('boolean').mask(wide['lead'].isna())
    return fitted.drop(columns='mode'), modes, wide[['tf', 'gene_apex', 'enhancer_apex', 'lead', 'primed']]
