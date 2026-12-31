"""Weinreb coverage, prediction set sizes and clonal validation (Figs. 2f–g and 3b)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from weinreb_common import (DISPLAY, SET_SIZE_COLOURS, TERMINAL, arguments, celltype_colours,
                            day6_terminal, load_inputs, save, set_size_group, set_style)


def prediction_summary(obs, sets):
    state = obs['state_info'].astype(str)
    time = obs['Time_Point'].astype(str)
    day24 = obs.index[time.isin(['2.0', '4.0']) & state.isin(TERMINAL)]
    rows = []
    for fate in TERMINAL:
        cells = day24[state.loc[day24] == fate]
        covered = sum(fate in s for s in sets.loc[cells])
        rows.append(dict(cell_type=fate, n_day24=len(cells), n_covered=covered, coverage=covered / len(cells)))
    coverage = pd.DataFrame(rows)
    size24 = sets.loc[day24].map(len)
    sizes = size24.value_counts().reindex(range(1, len(TERMINAL) + 1), fill_value=0)

    # Use the same fate labels in the Day 6 clone observations and the Day 4 predictions.
    clone = obs['clone_id']
    labelled = day6_terminal(obs) & clone.notna()
    fates = state[labelled].groupby(clone[labelled]).agg(set)
    day4 = obs.index[(time == '4.0') & (state == 'undiff') & clone.isin(fates.index)]
    matches = [bool(sets[cell] & fates[clone[cell]]) for cell in day4]
    summary = dict(mean_set_size_unlabelled=sets.map(len).mean(), n_unlabelled=len(sets),
                   n_day24_differentiated=len(day24), share_day24_size1=(size24 == 1).mean(),
                   n_day4_clonal=len(day4), clonal_day4=np.mean(matches),
                   min_coverage=coverage.coverage.min(),
                   min_coverage_type=coverage.loc[coverage.coverage.idxmin(), 'cell_type'])
    return summary, coverage, sizes


def plot_coverage(coverage, colours, figures):
    """Fig. 2f. Bars by type with the coverage on top and a red dashed line at 100%."""
    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    x = np.arange(len(coverage))
    ax.bar(x, coverage.coverage, color=[colours[t] for t in coverage.cell_type], width=0.8)
    ax.axhline(1, color='red', ls='--', lw=1.6)
    for xi, value in zip(x, coverage.coverage):
        ax.text(xi, value + 0.01, f'{100 * value:.3g}%' if value < 1 else '100%', ha='center', va='bottom', fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels([f'{DISPLAY.get(t, t)}\n({n})' for t, n in zip(coverage.cell_type, coverage.n_day24)],
                       rotation=45, ha='right', fontsize=13)
    ax.set_ylim(0, 1.1)
    ax.set_yticks([])
    ax.set_ylabel('Percentage coverage', fontsize=15)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    save(fig, figures, 'fig2f_coverage')


def plot_sizes(sizes, figures):
    """Fig. 2g. Log10 number of Day 2/4 differentiated cells by set size."""
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    for size, count in sizes.items():
        if count > 0:
            ax.bar(size, np.log10(count), color=SET_SIZE_COLOURS[set_size_group(size)], width=0.8)
    ax.set_xticks(range(1, 9))
    ax.set_xlabel('Size', fontsize=15)
    ax.set_ylabel('Log$_{10}$(Number of cells)', fontsize=15)
    ax.tick_params(labelsize=13)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    save(fig, figures, 'fig2g_set_size')


def plot_umap(obs, umap, sets, colours, figures):
    """Fig. 3b. Every cell shaded by its set size (labelled cells grey), differentiated cells by type."""
    state = obs['state_info'].astype(str)
    size = sets.reindex(obs.index).map(lambda s: len(s) if isinstance(s, set) else np.nan)
    shade = [SET_SIZE_COLOURS[set_size_group(int(v))] if v == v else (0.5, 0.5, 0.5) for v in size]
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.scatter(umap[:, 0], umap[:, 1], c=shade, s=10, alpha=0.5, linewidths=0, rasterized=True)
    differentiated = state != 'undiff'
    for t in pd.unique(state[differentiated]):
        m = (state == t).to_numpy()
        ax.scatter(umap[m, 0], umap[m, 1], c=colours[t], s=15, alpha=0.6, linewidths=0, rasterized=True)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel('UMAP 1', fontsize=14)
    ax.set_ylabel('UMAP 2', fontsize=14)
    types = [Line2D([], [], marker='o', ls='', color=colours[t], ms=8, label=DISPLAY.get(t, t))
             for t in pd.unique(state[differentiated])]
    first = ax.legend(handles=types, title='Terminal cell types', loc='upper left', bbox_to_anchor=(1.01, 1.0),
                      frameon=True, facecolor='#dddddd', edgecolor='none', fontsize=12, title_fontsize=12)
    ax.add_artist(first)
    sizes = [Patch(facecolor=c, edgecolor='black', lw=0.5, label=k) for k, c in SET_SIZE_COLOURS.items()]
    ax.legend(handles=sizes, title='Prediction set size', loc='lower left', bbox_to_anchor=(1.01, 0.0), ncol=2,
              frameon=True, facecolor='#dddddd', edgecolor='none', fontsize=12, title_fontsize=12)
    fig.tight_layout()
    save(fig, figures, 'fig3b_set_size_umap')


def main():
    args = arguments(__doc__)
    set_style()
    with load_inputs(args) as (obs, obsm, sets, _):
        summary, coverage, sizes = prediction_summary(obs, sets)
        groups = sets.map(lambda s: set_size_group(len(s))).value_counts(normalize=True)
        groups = groups.reindex(list(SET_SIZE_COLOURS), fill_value=0)
        tables = args.output_dir / 'tables'
        tables.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([summary]).to_csv(tables / 'prediction_set_claims.csv', index=False)
        coverage.to_csv(tables / 'fig2f_coverage.csv', index=False)
        sizes.rename_axis('set_size').to_csv(tables / 'fig2g_set_size.csv', header=['n_cells'])
        groups.rename_axis('set_size').to_csv(tables / 'fig3b_set_size_share.csv', header=['share_unlabelled'])

        colours = celltype_colours(obs)
        figures = args.output_dir / 'figures'
        plot_coverage(coverage, colours, figures)
        plot_sizes(sizes, figures)
        plot_umap(obs, np.asarray(obsm['X_umap']), sets, colours, figures)
        print(coverage.to_string(index=False))
        print(f"Day 4 clonal coverage: {summary['clonal_day4']:.2%} ({summary['n_day4_clonal']} cells)")


if __name__ == '__main__':
    main()
