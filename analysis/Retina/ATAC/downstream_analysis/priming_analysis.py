"""Reproduce the joint Retina RNA and ATAC analysis for Fig. 5g–l."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
import numpy as np
import pandas as pd

import retina_common as rc

HERE = Path(__file__).resolve().parent
ATAC = HERE.parent
ARROW = r'(Pseudotime $\rightarrow$)'
DIFF_CMAP = LinearSegmentedColormap.from_list('size_difference', rc.DIFF_COLOURS)


def save(fig, path):
    for ext in ['pdf', 'png']:
        fig.savefig(path.with_suffix(f'.{ext}'), bbox_inches='tight', dpi=300)
    plt.close(fig)


def draw_5g(ax, atac):
    """Show the six retained cell types on the ATAC UMAP."""
    for cell_type, colour in rc.CELL_COLOURS.items():
        cells = atac['umap'].loc[atac['cell_type'] == cell_type]
        ax.scatter(cells.umap1, cells.umap2, color=colour, label=cell_type, s=4, linewidths=0, rasterized=True)
    ax.set_aspect('equal')
    ax.set_axis_off()
    ax.legend(frameon=False, markerscale=3, ncol=3, loc='upper center', bbox_to_anchor=(0.5, 0.01),
              handletextpad=0.15, columnspacing=1.0)


def draw_5h(ax, strip, runs, legend=True):
    x = np.arange(len(rc.BINS))
    for offset, modality, colour in [(-0.2, 'RNA', rc.RNA_C), (0.2, 'ATAC', rc.ATAC_C)]:
        means, iqr = rc.bin_means(runs[modality]), rc.bin_iqr(runs[modality])
        err = np.vstack([means - iqr.q25, iqr.q75 - means]).clip(min=0)
        ax.bar(x + offset, means.values, 0.4, color=colour, edgecolor='black', linewidth=0.5, label=modality)
        ax.errorbar(x + offset, means.values, yerr=err, fmt='none', ecolor='black', elinewidth=0.8, capsize=2.5)
    ax.set_xticks(x, [f'{lo}-{hi}' for lo, hi in rc.BINS], fontsize=8.5)
    ax.set_xlim(-0.6, len(x) - 0.4)
    ax.set_ylim(0, 3.5)
    ax.set_yticks([0, 1, 2, 3])
    ax.set_ylabel('# of predicted fates for a cell')
    ax.set_xlabel(f'Recruitment iteration\n{ARROW}')
    if legend:
        ax.legend(loc='upper right', ncol=2, frameon=True, fancybox=False, edgecolor='none', facecolor='#e5e5e5',
                  borderaxespad=0.3)
    shares = rc.composition(runs['RNA'])
    bottom = np.zeros(len(shares))
    for cell_type in ['MPC', 'cyNpre', 'Npre']:
        values = shares.get(cell_type, pd.Series(0.0, index=shares.index)).values
        strip.bar(x, values, 0.75, bottom=bottom, color=rc.CELL_COLOURS[cell_type], label=cell_type)
        bottom += values
    strip.set_xlim(ax.get_xlim())
    strip.set_ylim(0, 1)
    strip.set_yticks([0, 1], ['0%', '100%'])
    strip.set_xticks([])
    strip.set_ylabel('Composition')


def draw_5i(ax, runs, colorbar=True):
    umap = runs['ATAC']['umap']
    _, smooth = rc.smoothed_difference(runs['RNA'], runs['ATAC'])
    labelled = umap.drop(smooth.index)
    ax.scatter(labelled.umap1, labelled.umap2, s=2.5, c='#dcdcdc', linewidths=0, rasterized=True)
    order = smooth.abs().sort_values().index
    points = ax.scatter(umap.loc[order, 'umap1'], umap.loc[order, 'umap2'], s=4, c=smooth.loc[order], cmap=DIFF_CMAP,
                        norm=Normalize(-2, 2), linewidths=0, rasterized=True)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title('Prediction size difference\n(Smoothed; absolute scale)')
    if colorbar:
        # inset at the top right, +2 (ATAC smaller) on the left
        cax = ax.inset_axes([0.5, 0.9, 0.46, 0.035])
        cbar = plt.colorbar(points, cax=cax, orientation='horizontal', ticks=[-2, 0, 2])
        cax.invert_xaxis()
        cax.xaxis.set_ticks_position('top')
        cax.set_xticklabels(['-2', '0', '2'], fontsize=8)
        cax.text(0.0, -0.6, 'ATAC\nsmaller', transform=cax.transAxes, ha='center', va='top', fontsize=8)
        cax.text(1.0, -0.6, 'RNA\nsmaller', transform=cax.transAxes, ha='center', va='top', fontsize=8)
    return smooth


def draw_trajectory(ax, fitted, modes, tf, title=None, ylabel=True):
    """Iso::ufit fits rescaled to [0, 1], dashed lines at the apexes."""
    apex = {}
    peak_label = 'Enhancers (Summed)' if tf == 'PRDM1' else 'Enhancer importance'
    for modality, colour, label in [('RNA', rc.RNA_C, 'Gene'), ('ATAC', rc.ATAC_C, peak_label)]:
        f = fitted[(fitted.modality == modality) & (fitted.tf == tf)].sort_values('iteration')
        lo, hi = f.fitted.min(), f.fitted.max()
        apex[modality] = modes[(modes.modality == modality) & (modes.tf == tf)]['mode'].iloc[0]
        scaled = (f.fitted - lo) / (hi - lo) if hi > lo else f.fitted
        ax.plot(f.iteration, scaled, color=colour, lw=1.8, label=f'{label}: apex {apex[modality]:g}')
        ax.axvline(apex[modality], color=colour, ls='--', lw=1.5)
    ax.set_xlim(39, -1)
    ax.set_ylim(-0.04, 1.06)
    ax.set_xticks([30, 20, 10, 0])
    ax.set_yticks([0, 1])
    ax.grid(color='#e6e6e6', lw=0.6)
    ax.legend(loc='best', fontsize=8, frameon=True, fancybox=False, edgecolor='none', framealpha=0.85)
    ax.set_xlabel(f'Recruitment iteration\n{ARROW}')
    if ylabel:
        ax.set_ylabel('Rescaled\nimportance score')
    ax.set_title(title or f'When does {tf} become\npredictive of {rc.FATE} fate?')
    return apex


def draw_5k(axes, values, coloured, colorbar=True):
    """PRDM1 imputed expression and summed enhancer accessibility, only on the cells in `coloured`."""
    for ax, column, title in [(axes[0], 'PRDM1_RNA_norm', 'PRDM1 gene\nexpression (Imputed)'),
                              (axes[1], 'PRDM1_peaks_norm', 'PRDM1 enhancer\naccessibility (Imputed)')]:
        shown = values.index.isin(coloured) & values[column].notna()
        ax.scatter(values.umap1[~shown], values.umap2[~shown], s=2.5, c='lightgrey', alpha=0.5, linewidths=0,
                   rasterized=True)
        order = values[shown].sort_values(column).index
        points = ax.scatter(values.umap1[order], values.umap2[order], s=3, c=values.loc[order, column], cmap='viridis',
                            vmin=0, vmax=1, linewidths=0, rasterized=True)
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_title(title)
    if colorbar:
        cbar = plt.colorbar(points, ax=axes[1], fraction=0.05, pad=0.02, ticks=[0, 1])
        cbar.ax.set_yticklabels(['Low', 'High'])
        cbar.set_label('Expr. value')


def draw_5l(ax, table):
    n_primed, n_total = int(table.primed.sum()), len(table)
    wedges, _ = ax.pie([n_primed, n_total - n_primed], colors=[rc.PRIMED_C, rc.NOT_PRIMED_C], startangle=90,
                       counterclock=True, explode=(0.04, 0), wedgeprops=dict(edgecolor='white', linewidth=2))
    for wedge, value in zip(wedges, [n_primed, n_total - n_primed]):
        angle = np.radians((wedge.theta1 + wedge.theta2) / 2)
        ax.text(0.55 * np.cos(angle), 0.55 * np.sin(angle), str(value), ha='center', va='center', fontsize=16,
                fontweight='bold', color='black')
    ax.set_title(f'SCOPE-based screen for candidate TF regulators:\n{rc.FATE} fate commitment')
    ax.legend(wedges, ['Evidence of priming', 'Lack of evidence'], loc='upper center', bbox_to_anchor=(0.5, 0.02),
              frameon=True, fancybox=False, edgecolor='none', facecolor='#e5e5e5')


def save_tables(tables, runs, curves, main, extended, audit, values, coloured):
    rows = []
    for modality, run in runs.items():
        means, iqr = rc.bin_means(run), rc.bin_iqr(run)
        for b, (lo, hi) in zip(means.index, rc.BINS):
            n = int(run['iteration'].between(lo, hi).sum())
            rows.append(dict(modality=modality, bin=b, mean_set_size=means[b], q25=iqr.q25[b],
                             q75=iqr.q75[b], n_cells=n))
    pd.DataFrame(rows).to_csv(tables / 'fig5h_set_size_by_bin.csv', index=False)
    composition = rc.composition(runs['RNA'])[['MPC', 'cyNpre', 'Npre']]
    composition.rename_axis('bin').to_csv(tables / 'fig5h_composition.csv')

    diff, smooth = rc.smoothed_difference(runs['RNA'], runs['ATAC'])
    types = runs['ATAC']['cell_type'].loc[diff.index]
    details = pd.DataFrame({'cell_type': types, 'rna_minus_atac': diff, 'smoothed': smooth})
    details.rename_axis('barcode').to_csv(tables / 'fig5i_cell_difference.csv')
    summary = [dict(cell_type=t, n_cells=len(d), mean_rna_minus_atac=d.mean(),
                    share_atac_smaller=(d > 0).mean(), share_rna_smaller=(d < 0).mean())
               for t, d in diff.groupby(types)]
    pd.DataFrame(summary).to_csv(tables / 'fig5i_difference_by_cell_type.csv', index=False)
    values.assign(coloured=values.index.isin(coloured)).to_csv(tables / 'fig5k_coloured_cells.csv')
    curves.loc[curves.tf.isin(main.tf)].to_csv(tables / 'importance_trajectories.csv', index=False)
    main.to_csv(tables / 'fig5l_tf_priming.csv', index=False)
    extended.to_csv(tables / 'tf_priming_with_otx2.csv', index=False)
    audit.to_csv(tables / 'merged_peak_membership.csv', index=False)


def save_figures(figures, runs, curves, modes, main, values, coloured):
    plt.rcParams.update({'font.family': 'sans-serif', 'pdf.fonttype': 42, 'ps.fonttype': 42,
                         'font.sans-serif': ['Nimbus Sans', 'Liberation Sans', 'DejaVu Sans'],
                         'font.size': 10, 'axes.titlesize': 11})
    fig, ax = plt.subplots(figsize=(4.4, 4.6))
    draw_5g(ax, runs['ATAC'])
    save(fig, figures / 'fig5g_cell_types_umap')

    fig, (ax, strip) = plt.subplots(2, 1, figsize=(4.4, 5.0), gridspec_kw=dict(height_ratios=[5, 1], hspace=0.55))
    draw_5h(ax, strip, runs)
    save(fig, figures / 'fig5h_set_size_by_iteration')

    fig, ax = plt.subplots(figsize=(4.4, 4.6))
    draw_5i(ax, runs)
    save(fig, figures / 'fig5i_size_difference_umap')

    fig, ax = plt.subplots(figsize=(4.0, 3.4))
    draw_trajectory(ax, curves, modes, 'PRDM1')
    save(fig, figures / 'fig5j_prdm1_importance')

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.6))
    draw_5k(axes, values, coloured)
    save(fig, figures / 'fig5k_prdm1_umaps')

    fig, ax = plt.subplots(figsize=(3.8, 3.8))
    draw_5l(ax, main)
    save(fig, figures / 'fig5l_tf_screen')

    tfs = ['PRDM1', 'NR2E1', 'NEUROD1', 'ONECUT2']
    fig, axes = plt.subplots(1, len(tfs), figsize=(3.8 * len(tfs), 3.4), gridspec_kw=dict(wspace=0.3))
    by_tf = main.set_index('tf')
    for ax, tf in zip(axes, tfs):
        status = 'primed' if by_tf.loc[tf, 'primed'] else 'not primed'
        title = f'{tf} ({status}, lead {by_tf.loc[tf, "lead"]:g})'
        draw_trajectory(ax, curves, modes, tf, title=title, ylabel=tf == tfs[0])
    save(fig, figures / 'supp_retina_priming_scope')


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rna_results', type=Path, default=ATAC.parent / 'RNA' / 'results')
    parser.add_argument('--atac_results', type=Path, default=ATAC / 'results')
    parser.add_argument('--coords', type=Path, default=ATAC / 'data' / 'atac_umap.csv')
    parser.add_argument('--links', type=Path, default=ATAC / 'data' / 'enhancer_links.csv')
    parser.add_argument('--pairs', type=Path, default=HERE / 'data' / 'cone_peak_gene_pairs.csv')
    parser.add_argument('--magic', type=Path, default=HERE / 'data' / 'prdm1_magic.csv')
    parser.add_argument('--output_dir', type=Path, default=ATAC / 'results')
    parser.add_argument('--rscript', default='Rscript', help='Rscript executable with the Iso package installed.')
    args = parser.parse_args()
    for folder in [args.rna_results, args.atac_results]:
        for filename in ['data_complete_results.h5ad', 'conformal_result.pkl']:
            if not (folder / filename).is_file():
                parser.error(f'Missing {folder / filename}. Run SCOPE for both modalities first.')
    for path in [args.coords, args.links, args.pairs, args.magic]:
        if not path.is_file():
            parser.error(f'Missing {path}. See the Retina ATAC README for inputs.')
    runs, coords, magic = rc.paired_inputs(args.rna_results, args.atac_results, args.coords, args.magic)
    mapping, audit = rc.tf_features(runs, args.pairs, args.links)
    curves, modes, extended = rc.ufit(rc.trajectories(runs, mapping), args.rscript)
    # The main panel reports individually matched TFs and the merged PRDM1 feature.
    excluded = audit.loc[~audit.in_fig5l, 'tf'].unique()
    main = extended.loc[~extended.tf.isin(excluded)].copy()
    if main.primed.isna().any():
        parser.error('At least one Fig. 5l trajectory has no measurable apex.')
    values, coloured = rc.prdm1_values(runs['RNA'], coords, magic)
    tables, figures = args.output_dir / 'tables', args.output_dir / 'figures'
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    save_tables(tables, runs, curves, main, extended, audit, values, coloured)
    save_figures(figures, runs, curves, modes, main, values, coloured)
    print(f'Fig. 5l: {main.primed.sum()} of {len(main)} TFs primed.')
    print(f'Including OTX2: {extended.primed.sum()} of {extended.primed.count()} evaluable TFs primed.')


if __name__ == '__main__':
    run()
