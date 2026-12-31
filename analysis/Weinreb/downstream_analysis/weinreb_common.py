"""Data loading and analysis helpers for the Weinreb (LARRY) figures."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import pickle
import sys

import anndata as ad
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WEINREB = HERE.parent
sys.path.insert(0, str(WEINREB.parents[1]))
from main.utils import compute_nn

BARCODES = WEINREB / 'data' / 'Complete_LARRY_dataset_adata_preprocessed_barcodes.h5ad'
MELLON = BARCODES.with_name(BARCODES.stem + '_palantir_mellon.h5ad')
TERMINAL = ('Monocyte', 'Neutrophil', 'Baso', 'Mast', 'Erythroid', 'Meg', 'Eos', 'Ccr7_DC')
PAIRS = {'Meg-Ery': ('Meg', 'Erythroid'), 'Mono-Neu': ('Monocyte', 'Neutrophil')}
K = 30
BRANCHPOINT_COLOURS = {'Meg-Ery': '#20B2AA', 'Mono-Neu': '#FF00FF'}
SET_SIZE_COLOURS = {'1': (0.93126922, 0.82019218, 0.7971481), '2': (0.78404409, 0.52926605, 0.62005689),
                    '3-5': (0.5151069, 0.29801048, 0.49050619), '6-8': (0.17508656, 0.11840023, 0.24215989)}
KEY_TFS = {'Meg-Ery': {'Meg': ['Mef2c'], 'Erythroid': ['Gata2', 'Bcl11a']},
           'Mono-Neu': {'Monocyte': ['Klf4', 'Irf8'], 'Neutrophil': ['Gfi1']}}
LONG_NAME = {'Meg': 'Megakaryocyte', 'Erythroid': 'Erythroid', 'Monocyte': 'Monocyte', 'Neutrophil': 'Neutrophil'}
DISPLAY = {'Ccr7_DC': 'DC'}


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--barcode_data', type=Path, default=BARCODES, help='Unfiltered H5AD with cell IDs (step 1)')
    parser.add_argument('--input_data', type=Path, default=MELLON, help='Mellon H5AD used by SCOPE (step 3)')
    parser.add_argument('--results_dir', type=Path, default=WEINREB / 'results', help='SCOPE outputs (step 4)')
    parser.add_argument('--output_dir', type=Path, help='Parent of figures/ and tables/ (default: --results_dir)')
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = args.results_dir
    for path in (args.barcode_data, args.input_data, args.results_dir / 'data_complete_results.h5ad',
                 args.results_dir / 'conformal_result.pkl'):
        if not path.is_file():
            parser.error(f'Missing {path}. See the workflow in the Weinreb README.')
    return args


def clone_ids(full):
    """Apply the five-cell cutoff before removing any cell types."""
    rows, cols = full.obsm['X_clone'].nonzero()
    if len(np.unique(rows)) != len(rows):
        raise ValueError('Expected at most one clone per cell in X_clone.')
    keep = np.bincount(cols)[cols] >= 5
    ids = pd.Series(np.nan, index=full.obs_names, name='clone_id')
    ids.iloc[rows[keep]] = cols[keep]
    return ids


@contextmanager
def open_h5ad(path):
    data = ad.read_h5ad(path, backed='r')
    try:
        yield data
    finally:
        data.file.close()


@contextmanager
def load_inputs(args):
    """Match the SCOPE run to the preprocessed data, preserving prediction order."""
    with open_h5ad(args.barcode_data) as full:
        clones = clone_ids(full)
    with (args.results_dir / 'conformal_result.pkl').open('rb') as handle:
        sets = pickle.load(handle)['prediction_set']['prediction_set']
    with open_h5ad(args.input_data) as source, open_h5ad(args.results_dir / 'data_complete_results.h5ad') as data:
        obs = source.obs[['Time_Point', 'state_info', 'palantir_pseudotime', 'mellon_log_density']].copy()
        if not (obs.index.is_unique and obs.index.equals(data.obs_names)):
            raise ValueError('The Mellon and SCOPE files must contain the same unique cells in the same order.')
        if not clones.index.is_unique or not obs.index.isin(clones.index).all():
            raise ValueError('The unfiltered barcode file must contain each input cell ID exactly once.')
        genes = source.var_names[source.var['highly_variable'].to_numpy()]
        if not genes.equals(data.var_names):
            raise ValueError('The SCOPE gene order must match the highly variable genes in the Mellon file.')
        for col in ('Time_Point', 'state_info', 'palantir_pseudotime'):
            if not np.array_equal(obs[col].to_numpy(), data.obs[col].to_numpy()):
                raise ValueError(f'Mismatched {col} in the Mellon and SCOPE files.')
        obs['clone_id'] = clones.loc[obs.index]
        expected = obs.index[~day6_terminal(obs)]
        if not sets.index.is_unique or len(sets) != len(expected) or not sets.index.isin(expected).all():
            raise ValueError('Expected one prediction set for every unlabelled cell.')
        if not sets.map(lambda s: isinstance(s, set) and bool(s) and s.issubset(TERMINAL)).all():
            raise ValueError('Expected nonempty prediction sets of Weinreb terminal labels.')
        yield obs, source.obsm, sets, data


def set_style():
    import matplotlib as mpl
    mpl.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Nimbus Sans', 'DejaVu Sans'],
                         'pdf.fonttype': 42, 'ps.fonttype': 42})


def save(fig, folder, stem):
    import matplotlib.pyplot as plt
    folder.mkdir(parents=True, exist_ok=True)
    for suffix in ('pdf', 'png'):
        fig.savefig(folder / f'{stem}.{suffix}', bbox_inches='tight', dpi=300)
    plt.close(fig)


def set_size_group(size):
    if size <= 2:
        return str(size)
    return '3-5' if size <= 5 else '6-8'


def celltype_colours(obs):
    """Assign tab10 colours in order of first appearance among differentiated cells."""
    import matplotlib.colors as mcolors
    import seaborn as sns
    state = obs['state_info'].astype(str)
    order = pd.unique(state[state != 'undiff'])
    return {t: mcolors.to_hex(c) for t, c in zip(order, sns.color_palette('tab10', n_colors=len(order)))}


def day6_terminal(obs):
    return (obs['Time_Point'].astype(str) == '6.0') & obs['state_info'].isin(TERMINAL)


def tf_genes(genes):
    names = (HERE / 'weinreb_tfs.txt').read_text().splitlines()
    missing = pd.Index(names).difference(genes)
    if len(missing):
        raise ValueError(f'Weinreb TFs missing from SCOPE features: {", ".join(missing)}')
    return names


def density_peaks(indices, density):
    """Follow each uphill path in neighbor order, reusing peaks reached by denser cells."""
    peaks = np.arange(len(density))
    for cell in np.argsort(density)[::-1]:
        peak = cell
        for neighbor in indices[cell][1:]:
            if density[neighbor] > density[peak]:
                peak = peaks[neighbor]
        peaks[cell] = peak
    return peaks


def density_cluster_branchpoint(sets, pca, density, k, a, b):
    """Keep the density cluster with the most cells whose set is exactly {a, b}."""
    keep = sets[sets.map(lambda s: s in ({a}, {b}, {a, b}))]
    cells = keep.index
    if len(cells) < k or not any(s == {a, b} for s in keep):
        raise ValueError(f'Insufficient candidates for the {a} and {b} branchpoint.')
    _, indices = compute_nn(pca.loc[cells].to_numpy(), k)
    labels = np.array([[a in s, b in s] for s in keep], dtype=bool)
    # A cell can only move to a neighbor that retains all its candidate fates.
    filtered = [row[np.all(labels[i] <= labels[row], axis=1)] for i, row in enumerate(indices)]
    peaks = density_peaks(filtered, density.loc[cells].to_numpy())
    clusters = {}
    for i, peak in enumerate(peaks):
        clusters.setdefault(peak, []).append(i)
    both = labels.all(axis=1)
    best = max(clusters, key=lambda center: both[clusters[center]].sum())
    table = pd.DataFrame([dict(center=cells[c], n_cells=len(p), n_set_both=int(both[p].sum()))
                          for c, p in clusters.items()])
    return keep, table.sort_values('n_set_both', ascending=False, kind='stable').reset_index(drop=True), cells[clusters[best]]


def branchpoint_importance(data, cells, genes, fates):
    """Weight per-round gene importances by the fraction of branchpoint cells recruited in that round."""
    weights = data.obs['iteration_recruited'].astype(int).loc[cells].value_counts(normalize=True)
    return sum(w * data.varm[f'feature_importance_hvg_iter_{i}'].loc[genes, list(fates)] for i, w in weights.items())
