"""Compare Persad RNA and ATAC prediction sets and Ery importance trajectories (Fig. 5b and 5e)."""
import argparse
from pathlib import Path
import pickle
import subprocess
from tempfile import TemporaryDirectory

import anndata as ad
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ATAC = HERE.parent
BINS = [(61, 63), (51, 60), (41, 50), (31, 40), (21, 30), (11, 20), (1, 10)]
BIN_NAMES = [f'{lo}-{hi}' for lo, hi in BINS]
N_ITER = 63
GENE = 'GATA2'
PEAKS = {'chr3:128457074-128457574': 'distal, +35.9 kb',
         'chr3:128492752-128493252': 'exonic, +0.2 kb'}
RNA_C, ATAC_C, SHUF_C = '#f05144', '#497cbf', '#a9a9a6'
CELL_COLOURS = {'HSC': '#e787b8', 'HMP': '#a05292', 'MEP': '#b0d468', 'DCPre': '#abbdd9'}
TEXT, TEXT_2, GRID = '#0b0b0b', '#52514e', '#e4e3df'


def shared_cells(data):
    """Check recruitment order against the ATAC run and use its cell type annotations."""
    reference = data['ATAC'].obs
    tbd = reference.index[reference['terminal_state_cluster'] == 'TBD']
    cells = reference.loc[tbd, ['celltype']].copy()
    cells['iteration'] = reference.loc[tbd, 'iteration_recruited'].astype(int) + 1
    if len(cells) != 4966 or set(cells['iteration']) != set(range(1, N_ITER + 1)):
        raise ValueError('Expected 4,966 unlabelled cells recruited over 63 iterations.')
    for name, result in data.items():
        if not result.obs_names.is_unique or not result.obs_names.sort_values().equals(reference.index.sort_values()):
            raise ValueError(f'Cell IDs in {name} differ from those in ATAC.')
        obs = result.obs.loc[reference.index]
        for key in ['palantir_pseudotime', 'terminal_state_cluster', 'iteration_recruited']:
            if not obs[key].equals(reference[key]):
                raise ValueError(f'{key} differs between {name} and ATAC.')
    return cells


def fig5b_tables(cells, runs):
    rows, early_rows = [], []
    for run, path in runs.items():
        with (path / 'conformal_result.pkl').open('rb') as handle:
            sets = pickle.load(handle)['prediction_set']['prediction_set'].reindex(cells.index)
        if sets.isna().any():
            raise ValueError(f'Missing prediction sets for {run}.')
        size = sets.map(len)
        per_iteration = size.groupby(cells['iteration']).mean()
        for (lo, hi), name in zip(BINS, BIN_NAMES):
            values = per_iteration.loc[lo:hi]
            in_bin = cells['iteration'].between(lo, hi)
            rows.append(dict(run=run, bin=name, n_cells=int(in_bin.sum()), median=values.median(),
                             q25=values.quantile(0.25), q75=values.quantile(0.75), cell_mean=size[in_bin].mean()))
        early = sets[cells['iteration'] >= 31].map(lambda s: '{' + ','.join(sorted(s)) + '}')
        for set_name, share in early.value_counts(normalize=True).items():
            early_rows.append(dict(run=run, prediction_set=set_name, share=share))
    composition = pd.DataFrame([dict(bin=name, celltype=ct,
                                     share=(cells.loc[cells['iteration'].between(lo, hi), 'celltype'] == ct).mean())
                                for (lo, hi), name in zip(BINS, BIN_NAMES) for ct in CELL_COLOURS])
    if not np.allclose(composition.groupby('bin')['share'].sum(), 1):
        raise ValueError('Unexpected cell types in the unlabelled cells.')
    return pd.DataFrame(rows), pd.DataFrame(early_rows), composition


def ery_importance(result):
    return pd.DataFrame({i + 1: result.varm[f'feature_importance_hvg_iter_{i}']['Ery']
                         for i in range(N_ITER)}).T


def fig5e_tables(rna, atac, rscript):
    """Fit Ery trajectories and compare each peak with its linked genes."""
    genes, peaks = ery_importance(rna), ery_importance(atac)
    frame = pd.concat([genes, peaks], axis=1, verify_integrity=True)
    long = frame.rename_axis('iteration').reset_index().melt(id_vars='iteration', var_name='feature',
                                                             value_name='importance')
    with TemporaryDirectory() as tmp:
        source, target = Path(tmp) / 'importance.csv', Path(tmp) / 'fits.csv'
        long.to_csv(source, index=False)
        subprocess.run([rscript, str(HERE / 'ufit_modes.R'), str(source), str(target)], check=True)
        fits = pd.read_csv(target, keep_default_na=False, na_values={'apex': ['NA'], 'rescaled': ['NA'],
                                                                    'fitted': ['NA']})
    modes = fits.groupby('feature')['apex'].first()
    pairs = atac.var['linked_genes'].str.split(';').explode().rename('gene').rename_axis('peak').reset_index()
    pairs = pairs[pairs['gene'].isin(genes.columns)].copy()
    pairs['peak_apex'] = pairs['peak'].map(modes)
    pairs['gene_apex'] = pairs['gene'].map(modes)
    pairs = pairs.dropna().astype({'peak_apex': int, 'gene_apex': int})
    pairs['lead'] = pairs['peak_apex'] - pairs['gene_apex']
    pairs['primed'] = pairs['lead'] > 1

    if set(pairs.loc[pairs['gene'] == GENE, 'peak']) != set(PEAKS):
        raise ValueError('Expected two GATA2-linked peaks with measurable importance.')
    labels = {GENE: f'{GENE} gene (RNA)', **{p: f'{p} ({label})' for p, label in PEAKS.items()}}
    curves = fits.set_index('feature').loc[list(labels)].rename(index=labels).reset_index()
    curves = curves[['iteration', 'importance', 'rescaled', 'fitted', 'feature']]
    apex = modes.loc[list(labels)].astype(int).rename(index=labels).reset_index()
    apex['lead_vs_gene'] = (apex['apex'] - modes[GENE]).where(apex['feature'] != labels[GENE])
    apex['primed'] = apex['lead_vs_gene'] > 1
    return curves, apex, pairs


def save(fig, stem):
    for extension in ('pdf', 'png'):
        fig.savefig(stem.with_suffix(f'.{extension}'), bbox_inches='tight', dpi=300)
    plt.close(fig)


def style_axis(ax):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2, labelsize=8)


def draw_bars(ax, by_bin, runs):
    x = np.arange(len(BINS))
    width = 0.8 / len(runs)
    for k, (run, colour, label) in enumerate(runs):
        s = by_bin[by_bin['run'] == run].set_index('bin').loc[BIN_NAMES]
        offset = (k - (len(runs) - 1) / 2) * width
        ax.bar(x + offset, s['median'], width=width * 0.94, color=colour, label=label, zorder=2)
        ax.errorbar(x + offset, s['median'], yerr=[s['median'] - s['q25'], s['q75'] - s['median']], fmt='none',
                    ecolor=TEXT, elinewidth=0.8, capsize=2, zorder=3)
    ax.set_xticks(x, BIN_NAMES)
    ax.set_xlim(-0.5, len(BINS) - 0.5)
    ax.set_ylim(0, 3.15)
    ax.set_yticks([0, 1, 2, 3])
    ax.grid(axis='y', color=GRID, linewidth=0.8, zorder=0)
    ax.set_ylabel('# of predicted fates for a cell', fontsize=9)
    style_axis(ax)


def draw_composition(ax, composition):
    x = np.arange(len(BINS))
    bottom = np.zeros(len(BINS))
    for ct, colour in CELL_COLOURS.items():
        share = composition[composition['celltype'] == ct].set_index('bin').loc[BIN_NAMES, 'share'].values
        ax.bar(x, share, bottom=bottom, width=0.8, color=colour, edgecolor='white', linewidth=0.5, label=ct)
        bottom += share
    ax.set_xlim(-0.5, len(BINS) - 0.5)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([0, 1], ['0%', '100%'], fontsize=7, color=TEXT_2)
    ax.set_ylabel('Composition', fontsize=8)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)


def fig5b_figure(by_bin, composition, runs, stem, title=None):
    fig = plt.figure(figsize=(4.6, 4.4), facecolor='white')
    grid = fig.add_gridspec(2, 1, height_ratios=[3.2, 0.55], hspace=0.42)
    ax = fig.add_subplot(grid[0])
    draw_bars(ax, by_bin, runs)
    ax.set_xlabel('Recruitment iteration (Pseudotime →)', fontsize=9)
    ax.legend(fontsize=8, frameon=False, loc='upper right')
    if title:
        ax.set_title(title, fontsize=9, loc='left')
    draw_composition(fig.add_subplot(grid[1]), composition)
    fig.legend(handles=[Patch(color=c, label=k) for k, c in CELL_COLOURS.items()], title='Cell type',
               loc='upper center', bbox_to_anchor=(0.5, 0.06), ncol=4, frameon=False, fontsize=8, title_fontsize=8)
    save(fig, stem)


def draw_trajectories(ax, long, apex, features, colours, labels):
    for feature, colour, label in zip(features, colours, labels):
        s = long[long['feature'] == feature].sort_values('iteration')
        ax.plot(s['iteration'], s['fitted'], color=colour, lw=2, label=label)
        a = apex[apex['feature'] == feature]['apex'].iloc[0]
        ax.axvline(a, color=colour, ls='--', lw=1.4)
    ax.set_xlim(64, 0)
    ax.set_xticks([60, 40, 20, 1])
    ax.set_ylim(-0.03, 1.05)
    ax.set_yticks([0, 1])
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_xlabel('Recruitment iteration\n(Pseudotime →)', fontsize=9)
    style_axis(ax)


def fig5e_figure(long, apex, figures):
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), facecolor='white', sharey=True)
    gene = f'{GENE} gene (RNA)'
    for ax, (peak, label) in zip(axes, PEAKS.items()):
        feature = f'{peak} ({label})'
        draw_trajectories(ax, long, apex, [feature, gene], [ATAC_C, RNA_C], ['Enhancer peak', 'Gene'])
        a = apex.set_index('feature').loc[feature]
        ax.set_title(f'{peak}\n{label}; apex {a["apex"]} vs gene {int(a["apex"] - a["lead_vs_gene"])}',
                     fontsize=8.5, loc='left')
    axes[0].set_ylabel('Rescaled\nimportance score', fontsize=9)
    axes[0].legend(fontsize=8, frameon=False, loc='lower left')
    save(fig, figures / 'fig5e_gata2_importance')


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rna_results', type=Path, default=ATAC.parent / 'RNA' / 'results')
    parser.add_argument('--atac_results', type=Path, default=ATAC / 'results')
    parser.add_argument('--shuffled_results', type=Path, help='Include the optional shuffled-peak control.')
    parser.add_argument('--output_dir', type=Path, default=ATAC / 'results')
    parser.add_argument('--rscript', default='Rscript', help='Rscript executable with Iso installed')
    args = parser.parse_args()
    runs = {'RNA': args.rna_results, 'ATAC': args.atac_results}
    if args.shuffled_results:
        runs['ATAC shuffled control'] = args.shuffled_results
    for name, path in runs.items():
        for filename in ['data_complete_results.h5ad', 'conformal_result.pkl']:
            if not (path / filename).is_file():
                parser.error(f'Missing {path / filename}. Run SCOPE for {name} first.')
    data = {name: ad.read_h5ad(path / 'data_complete_results.h5ad') for name, path in runs.items()}
    cells = shared_cells(data)
    by_bin, early, composition = fig5b_tables(cells, runs)
    curves, apex, pairs = fig5e_tables(data['RNA'], data['ATAC'], args.rscript)

    tables, figures = args.output_dir / 'tables', args.output_dir / 'figures'
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    by_bin.to_csv(tables / 'fig5b_set_size_by_bin.csv', index=False, float_format='%.4f')
    early.to_csv(tables / 'fig5b_early_prediction_sets.csv', index=False, float_format='%.4f')
    composition.to_csv(tables / 'fig5b_composition.csv', index=False, float_format='%.4f')
    curves.to_csv(tables / 'fig5e_importance_trajectories.csv', index=False, float_format='%.6g')
    apex.to_csv(tables / 'fig5e_apex.csv', index=False)
    pairs.to_csv(tables / 'fig5e_background_peak_gene_pairs.csv', index=False)

    plt.rcParams.update({'font.family': 'sans-serif', 'pdf.fonttype': 42, 'ps.fonttype': 42,
                         'font.sans-serif': ['Nimbus Sans', 'Liberation Sans', 'DejaVu Sans']})
    bars = [('RNA', RNA_C, 'RNA'), ('ATAC', ATAC_C, 'ATAC')]
    fig5b_figure(by_bin, composition, bars, figures / 'fig5b_set_size_by_iteration')
    if args.shuffled_results:
        bars.append(('ATAC shuffled control', SHUF_C, 'ATAC, shuffled peaks'))
        fig5b_figure(by_bin, composition, bars, figures / 'supp_fig5b_shuffled_control',
                     title='Negative control: peak values permuted across cells')
    fig5e_figure(curves, apex, figures)
    print(apex.to_string(index=False))


if __name__ == '__main__':
    run()
