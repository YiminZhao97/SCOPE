"""Select accessible Persad peaks linked to at least one gene for SCOPE."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

DATA = Path(__file__).resolve().parents[1] / 'data'


def link_table(path):
    """Adjust p-values within each gene after applying the correlation cutoff."""
    rows = []
    for gene, frame in pd.read_pickle(path).items():
        # The SEACells table stores a scalar zero for genes without peaks.
        if not isinstance(frame, pd.DataFrame) or frame.empty:
            continue
        df = frame[['cor', 'pval']].copy()
        selected = (df['cor'] >= 0.5) & df['pval'].notna()
        df['p_bh_strong'] = np.nan
        if selected.any():
            df.loc[selected, 'p_bh_strong'] = false_discovery_control(df.loc[selected, 'pval'], method='bh')
        df['link'] = df['p_bh_strong'] <= 0.05
        df['gene'] = gene
        rows.append(df.rename_axis('peak').reset_index())
    return pd.concat(rows, ignore_index=True)


def select_peaks(peaks, links, output):
    if not peaks.index.is_unique or not links['peak'].isin(peaks.index).all():
        raise ValueError('Peak identifiers differ between the accessibility and link tables.')

    per_peak = (links[links['link']].sort_values('cor', ascending=False).groupby('peak')
                .agg(n_linked_genes=('gene', 'size'), linked_genes=('gene', ';'.join),
                     best_gene=('gene', 'first'), best_cor=('cor', 'first'),
                     best_p_bh=('p_bh_strong', 'first')))
    kept = peaks.loc[peaks['pass_count'] & peaks.index.isin(per_peak.index)]
    kept = kept.drop(columns='pass_count').join(per_peak)
    gata2 = links.loc[links['gene'] == 'GATA2'].set_index('peak').join(peaks)
    gata2['kept'] = gata2['link'] & gata2['pass_count']
    gata2 = gata2.sort_values('cor', ascending=False)
    if (len(kept), gata2['kept'].sum()) != (793, 2):
        raise ValueError('Expected 793 SCOPE peaks and two retained GATA2 links.')

    output.mkdir(parents=True, exist_ok=True)
    kept.to_csv(output / 'kept_peaks.csv')
    gata2[['cor', 'pval', 'p_bh_strong', 'link', 'n_cells_open', 'pass_count',
           'kept', 'nearestGene', 'peakType']].to_csv(output / 'gata2_links.csv')
    print(f"Accessible: {peaks['pass_count'].sum()}, linked: {len(per_peak)}, "
          f"SCOPE: {len(kept)}")


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input_data', type=Path, default=DATA / 'peak_accessibility.csv')
    parser.add_argument('--links', type=Path, default=DATA / 'cd34_multiome_gene_peak_cors.p',
                        help='Trusted SEACells peak–gene correlation pickle')
    parser.add_argument('--output_dir', type=Path, default=DATA)
    args = parser.parse_args()
    for path in (args.input_data, args.links):
        if not path.is_file():
            parser.error(f'Missing {path}. See the Persad ATAC README for the inputs.')
    select_peaks(pd.read_csv(args.input_data, index_col='peak'), link_table(args.links), args.output_dir)


if __name__ == '__main__':
    run()
