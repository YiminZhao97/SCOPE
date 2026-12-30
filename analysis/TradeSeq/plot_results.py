"""Compare Setty and Persad branchpoint DEGs, expression and GO enrichment (Fig. 4d–f)."""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, linregress, pearsonr, t

matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
THREE_TERMS = {
    'GO:0034101': 'Erythrocyte\nhomeostasis',
    'GO:0002262': 'Myeloid\nhomeostasis',
    'GO:0048872': 'Homeostasis of\n# of cells',
}
TABLE_COLORS = {'both': '#000000', 'persad_only': '#D95F02', 'setty_only': '#A855F7'}
BAR = {'Setty': '#4A90E2', 'Persad': '#E25D5D'}
SCATTER_COLORS = {'both': '#000000', 'persad_only': '#D55E00', 'setty_only': '#B555FF'}

# Label anchors in data coordinates. Markers stay at their measured coordinates.
ANCHORS = {
    'C1QTNF4': (-3.19, -4.76), 'HOPX': (-2.63, -1.02),
    'CSF3R': (.30, -3.92), 'SORL1': (.46, -2.06),
    'EMP3': (-.40, 2.02), 'CTNNBL1': (2.60, .53),
    'GATA2': (1.24, -.85), 'SLC40A1': (-.32, 3.84), 'FCER1A': (4.79, 4.16),
}


def load_dataset(root, dataset):
    calls = pd.read_csv(root / 'tables' / f'deg_calls_{dataset}.csv', index_col='gene')
    means = pd.read_csv(root / 'tradeseq' / dataset / 'hvg_means.csv', index_col='gene',
                        float_precision='round_trip')
    if not (means.index.is_unique and calls.index.is_unique and means.index.isin(calls.index).all()):
        raise ValueError(f'{dataset}: expected unique HVGs matching the tested gene list.')
    go = pd.read_csv(root / 'go' / f'{dataset}.csv').set_index('ID', verify_integrity=True)
    return set(calls.index[calls.deg]), means[['Ery', 'Mono']], go


def compare(setty_degs, persad_degs, setty, persad):
    universe = set(setty.index) & set(persad.index)
    a, b = setty_degs & universe, persad_degs & universe
    table = [[len(a & b), len(b - a)], [len(a - b), len(universe) - len(a | b)]]
    either = sorted(a | b)
    if len(either) < 3:
        raise ValueError('Need at least three genes for the Fig. 4e regression confidence band.')
    values = pd.DataFrame(index=pd.Index(either, name='gene'))
    for dataset, means, degs in [('setty', setty, a), ('persad', persad, b)]:
        groups = means.loc[either, ['Ery', 'Mono']]
        valid = (np.isfinite(groups) & (groups > 0)).all(axis=1)
        if not valid.all():
            raise ValueError(f'{dataset}: log2FC requires positive, finite group means for '
                             f'{", ".join(groups.index[~valid])}.')
        values[f'{dataset}_ery'] = groups.Ery
        values[f'{dataset}_mono'] = groups.Mono
        values[f'{dataset}_deg'] = values.index.isin(degs)
    for dataset in ('setty', 'persad'):
        values[f'{dataset}_log2fc'] = np.log2(values[f'{dataset}_ery'] / values[f'{dataset}_mono'])
    values['category'] = np.select([values.setty_deg & values.persad_deg, values.persad_deg],
                                   ['both', 'persad_only'], default='setty_only')
    row = dict(setty_degs=len(setty_degs), persad_degs=len(persad_degs), shared_hvgs=len(universe),
               both=table[0][0], persad_only=table[0][1], setty_only=table[1][0], neither=table[1][1],
               fisher_p=fisher_exact(table, alternative='two-sided').pvalue, n_either=len(either),
               pearson_r=pearsonr(values.setty_log2fc, values.persad_log2fc).statistic,
               gata2_both='GATA2' in a & b, shared_degs=' '.join(sorted(a & b)))
    return row, values


def go_tables(setty, persad):
    shared = sorted(set(setty.index[setty['p.adjust'] < .05]) & set(persad.index[persad['p.adjust'] < .05]))
    table = setty.loc[shared, ['Description', 'ONTOLOGY']].rename(columns={'ONTOLOGY': 'ontology'})
    for prefix, go in [('setty', setty), ('persad', persad)]:
        table[f'{prefix}_GeneRatio'] = go.loc[shared, 'GeneRatio']
        table[f'{prefix}_p_adjust'] = go.loc[shared, 'p.adjust']
        table[f'{prefix}_genes'] = go.loc[shared, 'geneID']

    # Keep the three named terms separate from the full intersection.
    selected = []
    for term in THREE_TERMS:
        for dataset, go in [('Setty', setty), ('Persad', persad)]:
            record = go.reindex([term]).iloc[0]
            selected.append(dict(ID=term, Description=record.Description, dataset=dataset,
                                 GeneRatio=record.GeneRatio, p_adjust=record['p.adjust'], genes=record.geneID))
    return table.sort_values('setty_p_adjust'), pd.DataFrame(selected)


def save(fig, folder, stem):
    fig.savefig(folder / f'{stem}.pdf', bbox_inches='tight')
    fig.savefig(folder / f'{stem}.png', dpi=300, bbox_inches='tight')
    plt.close(fig)


def plot_4d(row, figures):
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.axis('off')
    mantissa, exponent = f"{row['fisher_p']:.1e}".split('e')
    ax.set_title(f'tradeSeq: Genes in branchpoint\nFisher p-value: {mantissa} x 10$^{{{int(exponent)}}}$', fontsize=17)
    cells = [['', 'Setty\nDEG', 'Setty\nnon-DEG'],
             ['Persad\nDEG', f"{row['both']}", f"{row['persad_only']}"],
             ['Persad\nnon-DEG', f"{row['setty_only']}", f"{row['neither']}"]]
    table = ax.table(cellText=cells, cellLoc='center', loc='center', bbox=[0, 0, 1, .85])
    table.auto_set_font_size(False)
    for cell in table.get_celld().values():
        cell.set_fontsize(16)
        cell.set_linewidth(1.5)
    for (r, c), key in {(1, 1): 'both', (1, 2): 'persad_only', (2, 1): 'setty_only'}.items():
        x, y = (c + .78) / 3, .85 * (1 - (r + .5) / 3)
        ax.scatter([x], [y], s=60, c=TABLE_COLORS[key], transform=ax.transAxes, clip_on=False, zorder=5)
    save(fig, figures, 'fig4d_deg_table')


def plot_4e(points, r):
    x = points.setty_log2fc.to_numpy()
    y = points.persad_log2fc.to_numpy()
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Nimbus Sans', 'Arial', 'DejaVu Sans'],
                         'pdf.fonttype': 42, 'ps.fonttype': 42, 'mathtext.default': 'regular'})
    fig = plt.figure(figsize=(6.80, 4.50))
    ax = fig.add_axes([.132, .181, .593, .683])
    # Keep the manuscript limits, expanding them if a new fit produces more extreme values.
    ax.set(xlim=(min(-4.85, x.min() - .1), max(4.85, x.max() + .1)),
           ylim=(min(-5.33, y.min() - .1), max(4.85, y.max() + .1)),
           xticks=range(-4, 5, 2), yticks=range(-4, 5, 2))
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_linewidth(1.55)
    ax.tick_params(labelsize=17, length=4, width=1.35, pad=3)

    # Ordinary least squares with a pointwise 95% confidence band for the fitted mean.
    model = linregress(x, y)
    grid = np.linspace(x.min(), x.max(), 200)
    fit = model.intercept + model.slope * grid
    error = y - (model.intercept + model.slope * x)
    variance = (error @ error) / (len(x) - 2)
    se = np.sqrt(variance * (1 / len(x) + (grid - x.mean())**2 / np.sum((x - x.mean())**2)))
    margin = t.ppf(.975, len(x) - 2) * se
    ax.fill_between(grid, fit - margin, fit + margin, color='#CCE0CC', lw=0)
    ax.plot(grid, fit, color='#006400', lw=2.45, ls=(0, (3.5, 3.5)))
    ax.axhline(0, color='red', ls=(0, (4, 4)), lw=2)
    ax.axvline(0, color='red', ls=(0, (4, 4)), lw=2)
    for group in ('persad_only', 'setty_only', 'both'):
        sub = points[points.category == group]
        ax.scatter(sub.setty_log2fc, sub.persad_log2fc, s=51, c=SCATTER_COLORS[group],
                   edgecolors='white' if group == 'both' else 'none', linewidths=.5, zorder=3)

    for name, row in points[points.category == 'both'].iterrows():
        u, v = ANCHORS.get(name, (row.setty_log2fc + .15, row.persad_log2fc + .2))
        ax.annotate(name, (row.setty_log2fc, row.persad_log2fc), xytext=(u, v), va='center',
                    ha='left' if u >= row.setty_log2fc and name != 'FCER1A' else 'right', fontsize=13.2,
                    arrowprops=dict(arrowstyle='-', color='black', lw=1.15, shrinkA=1.3, shrinkB=3.6),
                    zorder=4)
    ax.set_xlabel('Setty log$_2$FC (Ery / Mono)', fontsize=18, labelpad=3)
    ax.set_ylabel('Persad log$_2$FC (Ery / Mono)', fontsize=18, labelpad=2)
    fig.text(.51, .938, f'Log$_2$ fold-change correlation (r = {r:.2f})', fontsize=21,
             va='center', ha='center')

    legend = fig.add_axes([.751, .042, .238, .728], facecolor='#DCDCDC')
    legend.set(xticks=[], yticks=[], xlim=(0, 1), ylim=(0, 1))
    legend.spines[:].set_visible(False)
    for y_pos, key, label in [(.83, 'both', 'DEG in\nPersad\n& Setty'),
                              (.50, 'persad_only', 'DEG in\nonly\nPersad'),
                              (.17, 'setty_only', 'DEG in\nonly\nSetty')]:
        legend.scatter(.135, y_pos + .082, s=114, c=SCATTER_COLORS[key], edgecolors='none')
        legend.text(.255, y_pos, label, fontsize=19.5, linespacing=.98, ha='left', va='center')
    return fig


def bars(ax, terms, setty, persad, labels):
    x = np.arange(len(terms))
    width = .35
    handles = []
    for offset, (name, go) in zip((-width / 2, width / 2), (('Setty', setty), ('Persad', persad))):
        values = -np.log10(go.loc[terms, 'p.adjust'].to_numpy())
        drawn = ax.bar(x + offset, values, width=width, label=name, color=BAR[name], edgecolor='black', linewidth=.8, alpha=.85)
        handles.append(drawn)
        for bar, ratio in zip(drawn, go.loc[terms, 'GeneRatio']):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + .08, ratio, ha='center', va='bottom', fontsize=13)
    handles.append(ax.axhline(-np.log10(.05), color='#333333', ls=':', lw=2.2, label='Cutoff (0.05)', zorder=1))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=14)
    ax.set_ylabel('$-\\log_{10}$(adjusted p-value)', fontsize=15)
    ax.set_ylim(bottom=0)
    ax.spines[['top', 'right']].set_visible(False)
    return handles


def plot_three_terms(setty, persad, figures):
    fig, ax = plt.subplots(figsize=(8, 6))
    handles = bars(ax, list(THREE_TERMS), setty, persad, list(THREE_TERMS.values()))
    ax.set_title('GO Enrichment Analysis', fontsize=17)
    ax.legend(handles=handles, loc='upper left', frameon=True, fancybox=False, edgecolor='none', facecolor='#e6e6e6', fontsize=13)
    ax.set_ylim(top=ax.get_ylim()[1] * 1.15)
    fig.tight_layout()
    save(fig, figures, 'fig4f_go_barplot')


def plot_shared_terms(setty, persad, shared, figures):
    order = sorted(shared, key=lambda t: setty.loc[t, 'p.adjust'])
    fig, ax = plt.subplots(figsize=(10, .62 * len(order) + 1.6))
    y = np.arange(len(order))[::-1]
    height = .38
    handles = []
    for offset, (name, go) in zip((height / 2, -height / 2), (('Setty', setty), ('Persad', persad))):
        values = -np.log10(go.loc[order, 'p.adjust'].to_numpy())
        drawn = ax.barh(y + offset, values, height=height, label=name, color=BAR[name], edgecolor='black', linewidth=.8, alpha=.85)
        handles.append(drawn)
        for bar, ratio in zip(drawn, go.loc[order, 'GeneRatio']):
            ax.text(bar.get_width() + .05, bar.get_y() + bar.get_height() / 2, ratio, va='center', fontsize=10)
    handles.append(ax.axvline(-np.log10(.05), color='#333333', ls=':', lw=2.2, label='Cutoff (0.05)', zorder=1))
    ax.set_yticks(y)
    ax.set_yticklabels([f"{setty.loc[t, 'Description']} ({setty.loc[t, 'ONTOLOGY']})" for t in order], fontsize=12)
    ax.set_xlabel('$-\\log_{10}$(adjusted p-value)', fontsize=14)
    ax.set_xlim(right=ax.get_xlim()[1] * 1.08)
    ax.set_title('GO Enrichment Analysis', fontsize=17)
    ax.legend(handles=handles, loc='lower right', frameon=True, fancybox=False, edgecolor='none', facecolor='#e6e6e6', fontsize=13)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    save(fig, figures, 'fig4f_go_all_shared_terms')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output_dir', type=Path, default=HERE / 'results')
    root = parser.parse_args().output_dir
    tables, figures = root / 'tables', root / 'figures'
    figures.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'sans-serif',
                         'font.sans-serif': ['Nimbus Sans', 'Liberation Sans', 'DejaVu Sans'],
                         'pdf.fonttype': 42, 'ps.fonttype': 42})

    a, setty, setty_go = load_dataset(root, 'setty')
    b, persad, persad_go = load_dataset(root, 'persad')
    row, values = compare(a, b, setty, persad)
    shared, selected = go_tables(setty_go, persad_go)
    row.update(go_terms_shared=len(shared), go_three_terms_shared=len(set(shared.index) & set(THREE_TERMS)))
    summary = pd.DataFrame([row])
    summary.to_csv(tables / 'fig4_summary.csv', index=False)
    summary[['both', 'persad_only', 'setty_only', 'neither', 'fisher_p']].to_csv(
        tables / 'fig4d_contingency.csv', index=False)
    values.to_csv(tables / 'fig4e_log2fc.csv', index_label='gene')
    shared.to_csv(tables / 'fig4f_go_shared_terms.csv')
    selected.to_csv(tables / 'fig4f_go_three_terms.csv', index=False)
    print(f"Fig. 4d: {row['shared_hvgs']} shared HVGs, Fisher p = {row['fisher_p']:.5g}")
    print(f"Fig. 4e: {len(values)} genes, Pearson r = {row['pearson_r']:.5f}")
    print(f"Fig. 4f: {len(shared)} shared GO terms")

    plot_4d(row, figures)
    with plt.rc_context():
        fig = plot_4e(values, row['pearson_r'])
        fig.savefig(figures / 'fig4e_fold_change.pdf', metadata={'CreationDate': None})
        fig.savefig(figures / 'fig4e_fold_change.png', dpi=400)
        plt.close(fig)
    if selected.p_adjust.notna().all():
        plot_three_terms(setty_go, persad_go, figures)
    else:
        print('Skipping the three-term plot because a named term is missing from the GO results.')
    if not shared.empty:
        plot_shared_terms(setty_go, persad_go, sorted(shared.index), figures)


if __name__ == '__main__':
    main()
