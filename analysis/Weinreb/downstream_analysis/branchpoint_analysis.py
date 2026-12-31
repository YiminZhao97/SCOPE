"""Weinreb branchpoints, entropy slopes and transcription factor rankings (Fig. 3d–i)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import entropy

from weinreb_common import (BRANCHPOINT_COLOURS, K, KEY_TFS, LONG_NAME, PAIRS, arguments,
                            branchpoint_importance, celltype_colours, day6_terminal, density_cluster_branchpoint,
                            load_inputs, save, set_style, tf_genes)

PSEUDOTIME_WINDOW = {'Meg-Ery': (0.39, 0.69), 'Mono-Neu': (0.29, 0.72)}
MARKER = {1: 4, 2: 40, 3: 85, 4: 140}  # prediction-set size -> marker area; sizes above 4 drawn as 4


def marker(size):
    return MARKER[min(int(size), 4)] if size == size else MARKER[1]


# ----------------------------------------------------------------------------- figures
def plot_branchpoints_umap(obs, umap, cells, colours, figures):
    """Fig. 3d. Show the two branchpoints and labelled Day 6 cells on the UMAP."""
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.scatter(umap[:, 0], umap[:, 1], c='lightgrey', s=10, alpha=0.3, linewidths=0, rasterized=True)
    position = pd.Series(np.arange(len(obs)), index=obs.index)
    for pair, members in cells.items():
        p = position.loc[members].to_numpy()
        ax.scatter(umap[p, 0], umap[p, 1], c=BRANCHPOINT_COLOURS[pair], s=18, alpha=0.8, linewidths=0, rasterized=True)
    state = obs['state_info'].astype(str)
    labelled = day6_terminal(obs)
    for t in pd.unique(state[labelled]):
        m = (labelled & (state == t)).to_numpy()
        ax.scatter(umap[m, 0], umap[m, 1], c=colours[t], s=10, alpha=0.8, linewidths=0, rasterized=True)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel('UMAP 1', fontsize=14)
    ax.set_ylabel('UMAP 2', fontsize=14)
    handles = [Line2D([], [], marker='o', ls='', color=BRANCHPOINT_COLOURS[p], ms=9, label=f'Branchpoint: {p}') for p in cells]
    ax.legend(handles=handles, loc='upper left', frameon=True, facecolor='#dddddd', edgecolor='none', fontsize=13)
    fig.tight_layout()
    save(fig, figures, 'fig3d_branchpoints_umap')


def plot_density_pseudotime(obs, percentile, density, sets, bp, pair, colours, stem, title, figures):
    """Fig. 3f,g. Shade the interquartile range of branchpoint pseudotime percentiles."""
    a, b = PAIRS[pair]
    # Include the full branchpoint. Let the y-axis follow the observed density range.
    start, end = PSEUDOTIME_WINDOW[pair]
    bp_time = percentile.loc[bp]
    xlim = min(start, bp_time.min() - 0.01), max(end, bp_time.max() + 0.01)
    state = obs['state_info'].astype(str)
    with_fate = sets.index[sets.map(lambda s: a in s or b in s)]
    labelled = obs.index[day6_terminal(obs) & state.isin([a, b])]
    rng = np.random.default_rng(0)
    others = with_fate.difference(bp)
    shown = others[rng.random(len(others)) < 0.5].union(bp).union(labelled)
    size = sets.reindex(shown).map(lambda s: len(s) if isinstance(s, set) else np.nan)
    frame = pd.DataFrame(dict(x=percentile.loc[shown], y=density.loc[shown], size=size, state=state.loc[shown]))
    frame = frame[frame.x.between(*xlim)].sort_values('size', ascending=False, na_position='last')
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    grey = ~frame.state.isin([a, b])
    ax.scatter(frame.x[grey], frame.y[grey], s=[marker(v) for v in frame['size'][grey]], c='#b5b5b5', alpha=0.55,
               linewidths=0, rasterized=True)
    for t in (a, b):
        m = frame.state == t
        ax.scatter(frame.x[m], frame.y[m], s=[marker(v) for v in frame['size'][m]], c=colours[t], alpha=0.9,
                   edgecolors='white', linewidths=0.2, rasterized=True)
    inside = frame.loc[bp]
    ax.scatter(inside.x, inside.y, s=[max(marker(v), 14) for v in inside['size']], facecolors='none',
               edgecolors=BRANCHPOINT_COLOURS[pair], linewidths=1.1, rasterized=True)
    low, high = bp_time.quantile([0.25, 0.75])
    ax.axvspan(low, high, color=BRANCHPOINT_COLOURS[pair], alpha=0.2, lw=0)
    for edge in (low, high):
        ax.axvline(edge, color=BRANCHPOINT_COLOURS[pair], lw=2.5)
    ax.set_xlim(*xlim)
    ax.set_xlabel('Pseudotime (percentile rank)', fontsize=15)
    ax.set_ylabel('Mellon log density', fontsize=15)
    ax.tick_params(labelsize=13)
    ax.set_title(title, fontsize=14)
    handles = [Line2D([], [], marker='o', ls='', color='black', ms=np.sqrt(MARKER[s]), label=label)
               for s, label in ((1, 'Terminal or Size 1'), (2, 'Size 2'), (3, 'Size 3'), (4, 'Size 4+'))]
    ax.legend(handles=handles, title='Prediction\nset size', loc='center left', bbox_to_anchor=(1.02, 0.5),
              frameon=True, facecolor='#dddddd', edgecolor='none', fontsize=11, title_fontsize=11, labelspacing=1.2)
    fig.tight_layout()
    save(fig, figures, stem)


def plot_tf_importance(scores, pair, colours, stem, title, figures):
    """Fig. 3h,i. Solid boxes mark drivers of this fate and dashed boxes mark drivers of the other fate."""
    fig, axes = plt.subplots(2, 1, figsize=(6.4, 6.2), sharex=True)
    fates = PAIRS[pair]
    for ax, fate in zip(axes, fates):
        values = scores[fate].sort_values(ascending=False, kind='stable')
        rank = pd.Series(np.arange(1, len(values) + 1), index=values.index)
        ax.scatter(rank, values, s=12, c='black', linewidths=0)
        key = sorted([(g, f) for f, genes in KEY_TFS[pair].items() for g in genes], key=lambda gf: rank[gf[0]])
        top = values.iloc[0]
        for i, (gene, owner) in enumerate(key):
            colour = colours[owner]
            ax.scatter(rank[gene], values[gene], s=90, c=colour, edgecolors='black', linewidths=1.0, zorder=5)
            ax.annotate(gene, (rank[gene], values[gene]), xytext=(rank[gene] + 0.1 * len(values), top * (0.78 - 0.24 * i)),
                        fontsize=13, color=colour, zorder=6, arrowprops=dict(arrowstyle='-', color=colour, lw=1),
                        bbox=dict(boxstyle='round,pad=0.25', fc='white', ec=colour, lw=1.5, ls='-' if owner == fate else '--'))
        ax.text(0.98, 0.92, LONG_NAME[fate], transform=ax.transAxes, ha='right', va='top', fontsize=13)
        ax.set_ylabel('Importance score', fontsize=13)
        ax.tick_params(labelsize=11)
        ax.spines[['top', 'right']].set_visible(False)
    axes[1].set_xlabel('TF rank by importance', fontsize=13)
    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    save(fig, figures, stem)


def entropy_test(candidates, cells, pseudotime, scores):
    """One-sided test against 5,000 equally sized subsets drawn without replacement."""
    rng = np.random.default_rng(2025)
    x = pseudotime.loc[candidates].to_numpy()
    y = entropy(scores.loc[candidates].to_numpy(), axis=1)

    def slope(index):
        centered = x[index] - x[index].mean()
        return (centered * y[index]).sum() / (centered * centered).sum()

    observed = slope(candidates.get_indexer(cells))
    null = np.array([slope(rng.permutation(len(candidates))[:len(cells)]) for _ in range(5000)])
    below = int((null <= observed).sum())
    summary = dict(n_branchpoint=len(cells), n_candidates=len(candidates), observed_slope=observed,
                   n_draws=len(null), n_null_at_or_below=below, p_value=(1 + below) / (len(null) + 1),
                   null_min=null.min(), null_q01=np.quantile(null, 0.01), null_median=np.median(null),
                   null_q99=np.quantile(null, 0.99), null_max=null.max())
    return summary, null


def plot_entropy(test, null, figures):
    """Fig. 3e. Show the measured slope on its true scale and enlarge the null distribution."""
    fig, ax = plt.subplots(figsize=(7, 4.5), layout='constrained')
    observed = test['observed_slope']
    ax.hist(null, bins=40, color='#546c89', label=f'{len(null):,} random subsets')
    ax.axvline(observed, color='#b33134', lw=2, ls='--', label=f'Meg-Ery slope = {observed:.2f}')
    ax.set(xlabel='Slope of entropy against pseudotime', ylabel='Number of subsets')
    ax.legend(loc='upper left', bbox_to_anchor=(0.07, 1), frameon=False, title=f"One-sided p = {test['p_value']:.4g}")
    if observed < null.min() - np.ptp(null):
        inset = ax.inset_axes([0.38, 0.22, 0.45, 0.48])
        inset.hist(null, bins=40, color='#546c89')
        inset.set_title('Null distribution', fontsize=10)
        inset.tick_params(labelsize=9)
    save(fig, figures, 'fig3e_entropy_slopes')


def clone_summary(obs, cells, a, b):
    """Count the largest undifferentiated clones that contain both differentiated fates."""
    clone = obs['clone_id']
    state = obs['state_info'].astype(str)
    differentiated = state != 'undiff'
    clone_fates = state[differentiated].groupby(clone[differentiated]).agg(set)
    counts = clone[~differentiated].groupby(clone[~differentiated]).size()
    present = clone.loc[cells].dropna().unique()

    def bipotent(counts):
        largest = counts.sort_values(ascending=False).head(10).index
        return sum({a, b} <= clone_fates.get(i, set()) for i in largest)

    return dict(top10_branchpoint_clones_mono_and_neu=bipotent(counts.reindex(present).dropna()),
                top10_all_clones_mono_and_neu=bipotent(counts), n_branchpoint_clones=len(present))


def branchpoint_summary(pair, keep, table, cells, obs, xy, density, percentile):
    a, b = PAIRS[pair]
    pseudotime = obs['palantir_pseudotime'].astype(float)
    state = obs['state_info'].astype(str)
    row = dict(branchpoint=pair, k=K, n_candidates=len(keep),
               n_candidates_set_both=int(keep.map(lambda s: s == {a, b}).sum()), n_cells=len(cells),
               n_cells_set_both=int(table.n_set_both.iloc[0]),
               runner_up_set_both=int(table.n_set_both.iloc[1]) if len(table) > 1 else 0,
               median_pseudotime=pseudotime.loc[cells].median(),
               pseudotime_percentile_q25=percentile.loc[cells].quantile(0.25),
               pseudotime_percentile_q75=percentile.loc[cells].quantile(0.75),
               median_density=density.loc[cells].median())
    for fate in (a, b):
        median = pseudotime[state == fate].median()
        row[f'share_earlier_than_median_{fate}_cell'] = (pseudotime.loc[cells] < median).mean()
    if pair == 'Mono-Neu':
        centre = {f: xy.loc[day6_terminal(obs) & (state == f)].mean() for f in (a, b)}
        d = {f: np.hypot(xy.loc[cells].x - centre[f].x, xy.loc[cells].y - centre[f].y) for f in (a, b)}
        row['share_nearer_monocyte_centroid'] = (d[a] < d[b]).mean()
        row.update(clone_summary(obs, cells, a, b))
    return row


def key_tf_ranks(pair, scores):
    a, b = PAIRS[pair]
    drivers = KEY_TFS[pair]
    for fate, other in ((a, b), (b, a)):
        rank = scores[fate].rank(ascending=False, method='first').astype(int)
        holds = rank.loc[drivers[fate]].max() < rank.loc[drivers[other]].min()
        for gene in drivers[a] + drivers[b]:
            yield dict(branchpoint=pair, classifier=fate, gene=gene, rank=rank[gene],
                       n_tfs=len(rank), own_drivers_rank_first=holds)


def analyse(obs, obsm, sets, data, output_dir):
    figures, tables = output_dir / 'figures', output_dir / 'tables'
    tables.mkdir(parents=True, exist_ok=True)
    pca = pd.DataFrame(np.asarray(obsm['X_pca']), index=obs.index)
    umap = np.asarray(obsm['X_umap'])
    xy = pd.DataFrame(umap, index=obs.index, columns=['x', 'y'])
    density = obs['mellon_log_density'].astype(float)
    pseudotime = obs['palantir_pseudotime'].astype(float)
    percentile = pseudotime.rank(pct=True)
    colours = celltype_colours(obs)
    tfs = tf_genes(data.var_names)
    summary, members, clusters, importance, ranks = [], [], [], [], []
    tests, draws, branchpoints = [], [], {}
    for pair, (a, b) in PAIRS.items():
        keep, table, cells = density_cluster_branchpoint(sets, pca, density, K, a, b)
        branchpoints[pair] = cells
        summary.append(branchpoint_summary(pair, keep, table, cells, obs, xy, density, percentile))
        members.append(pd.DataFrame(dict(branchpoint=pair, cell=cells,
                                         prediction_set=[','.join(sorted(sets[c])) for c in cells])))
        clusters.append(table.assign(branchpoint=pair))

        scores = branchpoint_importance(data, cells, tfs, (a, b))
        importance.append(scores.assign(branchpoint=pair).rename_axis('gene').reset_index())
        ranks.extend(key_tf_ranks(pair, scores))
        test, null = entropy_test(keep.index, cells, pseudotime, data.obsm['dummy_label'])
        tests.append(dict(branchpoint=pair, **test))
        draws.append(pd.DataFrame(dict(branchpoint=pair, draw=np.arange(len(null)), slope=null)))
        if pair == 'Meg-Ery':
            plot_entropy(test, null, figures)
        density_panel, tf_panel = ('3f', '3h') if pair == 'Meg-Ery' else ('3g', '3i')
        slug = pair.lower().replace('-', '_')
        plot_density_pseudotime(obs, percentile, density, sets, cells, pair, colours,
                                f'fig{density_panel}_{slug}_density_pseudotime', f'{pair} branchpoint', figures)
        plot_tf_importance(scores, pair, colours, f'fig{tf_panel}_tf_importance_{slug}',
                           f'TFs in differentiation ({pair} branchpoint)', figures)
        print(f"{pair}: {len(cells)} cells, entropy slope {test['observed_slope']:.2f}, p = {test['p_value']:.4g}")

    plot_branchpoints_umap(obs, umap, branchpoints, colours, figures)
    pd.DataFrame(summary).to_csv(tables / 'branchpoint_summary.csv', index=False)
    pd.concat(members).to_csv(tables / 'branchpoint_cells.csv', index=False)
    pd.concat(clusters).to_csv(tables / 'branchpoint_clusters.csv', index=False)
    pd.concat(importance).to_csv(tables / 'tf_importance.csv', index=False)
    pd.DataFrame(ranks).to_csv(tables / 'key_tf_ranks.csv', index=False)
    pd.DataFrame(tests).to_csv(tables / 'entropy_test_5000.csv', index=False)
    pd.concat(draws).to_csv(tables / 'entropy_null_draws_5000.csv', index=False)


def main():
    args = arguments(__doc__)
    set_style()
    with load_inputs(args) as inputs:
        analyse(*inputs, args.output_dir)


if __name__ == '__main__':
    main()
