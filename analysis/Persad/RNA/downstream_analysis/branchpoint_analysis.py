"""Locate the Persad Mono–Ery branchpoint and generate Fig. 4c, 4h and 4j."""
import argparse
from pathlib import Path
import pickle
import sys

import anndata as ad
import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import entropy

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
RNA = HERE.parent
sys.path.insert(0, str(RNA.parents[2]))
from main.utils import compute_nn

INPUT = RNA / 'data' / 'cd34_multiome_rna_palantir_without_cDC_CLP_vae.h5ad'
DENSITY = HERE / 'persad_mellon_density.csv'
# Palantir stores the terminal cell IDs as column names.
TERMINALS = {
    'cd34_multiome_rep2#CTTCGCGTCAGCATTA-1': 'Ery',
    'cd34_multiome_rep2#TTTCCTGAGCTGTAAC-1': 'Mono',
}
K = 40
N_PERMUTATIONS, ENTROPY_SEED = 5000, 2025
SCOPE_SETS = ({'Ery'}, {'Mono'}, {'Ery', 'Mono'})
FATES = {'Mono': ('Monocyte', '#1f77b4'), 'Ery': ('Erythroid', '#2ca02c'), 'DC': ('DC', '#ff7f0e')}
KEY_TFS = {'Mono': ['CEBPD'], 'Ery': ['GATA2', 'NFIA']}
TF_COLORS = {'Mono': '#3C6DB4', 'Ery': '#3A9A3A'}


def check_inputs(source, data, sets):
    """Check that the SCOPE files and the preprocessed cells come from the same input."""
    hvg = source.var_names[source.var['highly_variable'].to_numpy()]
    if not source.obs_names.is_unique or not source.obs_names.equals(data.obs_names):
        raise ValueError('Cell IDs and order must match between the two H5AD files.')
    if len(hvg) != 2499 or not hvg.is_unique or not hvg.equals(data.var_names):
        raise ValueError('The SCOPE genes must match the preprocessed HVGs in order.')
    labels = source.obs['celltype'].astype(str).map({'pDC': 'DC', 'Ery': 'Ery', 'Mono': 'Mono'}).fillna('TBD')
    if not labels.equals(data.obs['terminal_state_cluster'].astype(str)):
        raise ValueError('Initial labels differ between the two H5AD files.')
    if not np.array_equal(source.obs['palantir_pseudotime'], data.obs['palantir_pseudotime']):
        raise ValueError('Palantir pseudotime differs between the two H5AD files.')
    for key in ('imputed_hvg', 'vae_latent_space'):
        if not np.array_equal(np.asarray(source.obsm[key], dtype=np.float32), data.obsm[key]):
            raise ValueError(f'{key} differs between the two H5AD files.')
    if not sets.index.is_unique or set(sets.index) != set(labels.index[labels == 'TBD']):
        raise ValueError('Expected one prediction set per initially unlabelled cell.')


def load_density(path, cells):
    """Use only the per-cell scores from the independent Mellon calculation."""
    density = pd.read_csv(path, index_col='cell', float_precision='round_trip')['mellon_log_density']
    if len(density) != 6512 or not density.index.is_unique or not cells.isin(density.index).all():
        raise ValueError('Expected the RNA density table for 6,512 non-CLP cells, including all SCOPE cells.')
    if not np.isfinite(density).all():
        raise ValueError('Mellon log densities must be finite.')
    return density.loc[cells]


def density_peaks(indices, density):
    """Follow increasing density in neighbor order, reusing each higher neighbor's peak."""
    peaks = np.arange(len(density))
    for cell in np.argsort(-density):
        # The first neighbor is the cell itself.
        for neighbor in indices[cell][1:]:
            if density[neighbor] > density[peaks[cell]]:
                peaks[cell] = peaks[neighbor]
    return peaks


def localize(eligible, pca, density):
    """Select the density cluster with the most joint Mono–Ery prediction sets."""
    cells = eligible.index
    if len(cells) < K or not any(s == {'Ery', 'Mono'} for s in eligible):
        raise ValueError(f'Need at least {K} eligible cells and at least one joint Mono–Ery prediction.')
    _, indices = compute_nn(pca.loc[cells].to_numpy(), K)
    # A neighbor must retain every fate in the query cell's prediction set.
    labels = np.array([['Mono' in s, 'Ery' in s] for s in eligible])
    filtered = [row[np.all(labels[i] <= labels[row], axis=1)] for i, row in enumerate(indices)]
    peaks = density_peaks(filtered, density.loc[cells].to_numpy())
    assignments = pd.DataFrame({'center': cells[peaks], 'both': labels.all(axis=1)}, index=cells)
    clusters = (assignments.groupby('center', sort=False)['both']
                .agg(n_cells='size', n_ery_mono='sum')
                .sort_values('n_ery_mono', ascending=False, kind='stable'))
    selected = cells[assignments['center'] == clusters.index[0]]
    return clusters.reset_index(), selected


def entropy_test(cells, candidates, pseudotime, fate_scores):
    """Compare the branchpoint entropy slope to equally sized samples of eligible cells."""
    def slope(x, y):
        x = x - x.mean(axis=-1, keepdims=True)
        return (x * y).sum(axis=-1) / (x * x).sum(axis=-1)

    rng = np.random.default_rng(ENTROPY_SEED)
    value = pd.Series(entropy(fate_scores.loc[candidates].to_numpy(), axis=1), index=candidates)
    time = pseudotime.loc[candidates].to_numpy()
    observed = slope(pseudotime.loc[cells].to_numpy(), value.loc[cells].to_numpy())
    draws = np.argsort(rng.random((N_PERMUTATIONS, len(candidates))), axis=1)[:, :len(cells)]
    null = slope(time[draws], value.to_numpy()[draws])
    return dict(entropy_slope=float(observed), share_of_draws_steeper=float((null < observed).mean()))


def weighted_importance(data, cells):
    """Weight each iteration by the fraction of branchpoint cells recruited in it."""
    tfs = (HERE / 'persad_tfs.txt').read_text().splitlines()
    missing = pd.Index(tfs).difference(data.var_names)
    if len(missing):
        raise ValueError(f'Persad TFs missing from the SCOPE features: {", ".join(missing)}')
    weights = data.obs['iteration_recruited'].astype(int).loc[cells].value_counts(normalize=True)
    scores = pd.DataFrame(0.0, index=tfs, columns=['Mono', 'Ery'])
    for iteration, weight in weights.items():
        table = data.varm[f'feature_importance_hvg_iter_{iteration}']
        scores += weight * table.loc[tfs, scores.columns]
    return scores


def save_tf_tables(scores, tables):
    ranks = scores.rank(ascending=False, method='first').astype(int)
    table = scores.add_prefix('importance_').join(ranks.add_prefix('rank_'))
    table.rename_axis('gene').sort_values('rank_Mono').to_csv(tables / 'tf_importance.csv')
    rows = []
    genes = KEY_TFS['Mono'] + KEY_TFS['Ery']
    for fate, drivers in KEY_TFS.items():
        order = ranks.loc[genes, fate]
        holds = order.loc[drivers].max() < order.drop(drivers).min()
        rows.append(dict(fate=fate, n_tfs=len(scores), order_holds=holds, **order.to_dict()))
    pd.DataFrame(rows).to_csv(tables / 'key_tf_ranks.csv', index=False)


def save(fig, folder, stem):
    fig.savefig(folder / f'{stem}.pdf', bbox_inches='tight')
    fig.savefig(folder / f'{stem}.png', dpi=300, bbox_inches='tight')
    plt.close(fig)


def plot_branchpoint_umap(umap, labels, branchpoint, folder, stem):
    """Show the branchpoint and labelled terminal clusters on the Persad UMAP."""
    fig, ax = plt.subplots(figsize=(8, 6.5))
    ax.scatter(umap.x, umap.y, s=100, c='grey', alpha=.5, linewidths=0)
    chosen = umap.loc[branchpoint]
    ax.scatter(chosen.x, chosen.y, s=100, c='red', edgecolors='black', linewidths=.2)
    for fate, (_, color) in FATES.items():
        cells = umap[labels == fate]
        ax.scatter(cells.x, cells.y, s=100, c=color, linewidths=0)
    handles = [Line2D([], [], ls='', marker='o', ms=10, color=color, label=name) for name, color in FATES.values()]
    handles.append(Line2D([], [], ls='', marker='o', ms=10, color='red', mec='black', mew=.2, label='Branchpoint'))
    ax.legend(handles=handles, loc='upper left', fontsize=20, frameon=False, handletextpad=.3)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[:].set_visible(True)
    fig.tight_layout()
    save(fig, folder, stem)


def plot_tf_importance(scores, fate, title, folder, stem):
    """Mark lineage TFs with solid outlines and the other lineage with dashed outlines."""
    values = scores[fate].sort_values(ascending=False, kind='stable')
    rank = pd.Series(np.arange(1, len(values) + 1), index=values.index)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.scatter(rank, values, s=14, c='black', linewidths=0)
    key = sorted(KEY_TFS['Mono'] + KEY_TFS['Ery'], key=rank.get)
    top = values.iloc[0]
    for i, gene in enumerate(key):
        group = 'Mono' if gene in KEY_TFS['Mono'] else 'Ery'
        color = TF_COLORS[group]
        ax.scatter(rank[gene], values[gene], s=110, c=color, edgecolors='black', linewidths=1.2, zorder=5)
        ax.annotate(gene, (rank[gene], values[gene]), xytext=(rank[gene] + .08 * len(values), top * (.82 - .16 * i)),
                    fontsize=15, color=color, zorder=6, arrowprops=dict(arrowstyle='-', color=color, lw=1),
                    bbox=dict(boxstyle='round,pad=0.3', fc='white', ec=color, lw=1.6, ls='-' if group == fate else '--'))
    ax.set_title(title, fontsize=16)
    ax.set_xlabel('TFs rank (decreasing value)', fontsize=15)
    ax.set_ylabel('Importance score', fontsize=15)
    ax.tick_params(labelsize=12)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    save(fig, folder, stem)


def analyze(source, data, sets, density_path, output):
    check_inputs(source, data, sets)
    pca = pd.DataFrame(np.asarray(source.obsm['X_pca']), index=source.obs_names)
    umap = pd.DataFrame(np.asarray(source.obsm['X_umap'])[:, :2], index=source.obs_names, columns=['x', 'y'])
    pseudotime = source.obs['palantir_pseudotime']
    probs = source.obsm['palantir_fate_probabilities']
    fates = probs.loc[:, list(TERMINALS)].rename(columns=TERMINALS)
    density = load_density(density_path, source.obs_names)
    # Keep the prediction order for the neighbor search and the seeded entropy test.
    eligible = sets[sets.map(lambda s: s in SCOPE_SETS)]
    clusters, cells = localize(eligible, pca, density)
    test = entropy_test(cells, eligible.index, pseudotime, data.obsm['dummy_label'])
    scores = weighted_importance(data, cells)
    summary = dict(
        dataset='Persad', k=K, n_cells=len(cells),
        median_pseudotime=float(pseudotime.loc[cells].median()),
        n_ery_biased=int((fates.loc[cells, 'Ery'] > fates.loc[cells, 'Mono']).sum()),
        **test, n_set_ery_mono=int(clusters.iloc[0]['n_ery_mono']),
    )
    details = pd.DataFrame({
        'umap_x': umap.loc[cells, 'x'], 'umap_y': umap.loc[cells, 'y'],
        'palantir_pseudotime': pseudotime.loc[cells],
        'fate_Ery': fates.loc[cells, 'Ery'], 'fate_Mono': fates.loc[cells, 'Mono'],
        'prediction_set': sets.loc[cells].map(lambda s: ','.join(sorted(s))),
    })
    tables, figures = output / 'tables', output / 'figures'
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    clusters.to_csv(tables / 'branchpoint_clusters.csv', index=False)
    details.rename_axis('cell').to_csv(tables / 'branchpoint_cells.csv')
    pd.DataFrame([summary]).to_csv(tables / 'branchpoint_summary.csv', index=False)
    save_tf_tables(scores, tables)

    plt.rcParams.update({'font.family': 'sans-serif', 'pdf.fonttype': 42, 'ps.fonttype': 42,
                         'font.sans-serif': ['Nimbus Sans', 'Liberation Sans', 'DejaVu Sans']})
    plot_branchpoint_umap(umap, data.obs['terminal_state_cluster'], cells, figures, 'fig4c_branchpoint_umap')
    for fate, panel in [('Mono', 'fig4h'), ('Ery', 'fig4j')]:
        plot_tf_importance(scores, fate, f'Persad: TFs in {fate}. differentiation',
                           figures, f'{panel}_tf_importance_{fate.lower()}')
    print(pd.DataFrame([summary]).to_string(index=False))


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input_data', type=Path, default=INPUT,
                        help='AnnData produced by preprocess/run_vae.py')
    parser.add_argument('--density', type=Path, default=DENSITY,
                        help='Cell-indexed RNA density CSV (defaults to the supplied Mellon values)')
    parser.add_argument('--results_dir', type=Path, default=RNA / 'results',
                        help='Directory containing both files from SCOPE-Persad-RNA.py')
    parser.add_argument('--output_dir', type=Path, help='Parent for tables/ and figures/ (defaults to --results_dir)')
    args = parser.parse_args()
    result = args.results_dir / 'data_complete_results.h5ad'
    predictions = args.results_dir / 'conformal_result.pkl'
    for path in (args.input_data, args.density, result, predictions):
        if not path.is_file():
            parser.error(f'Missing {path}. Check the preprocessing and SCOPE output paths.')
    with predictions.open('rb') as handle:
        sets = pickle.load(handle)['prediction_set']['prediction_set']
    source = ad.read_h5ad(args.input_data, backed='r')
    try:
        analyze(source, ad.read_h5ad(result), sets, args.density, args.output_dir or args.results_dir)
    finally:
        source.file.close()


if __name__ == '__main__':
    run()
