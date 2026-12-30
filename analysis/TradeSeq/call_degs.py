"""Combine per-seed tradeSeq pattern tests for the two Mono–Ery branchpoints."""
import argparse
from pathlib import Path

import pandas as pd
from statsmodels.stats.multitest import multipletests

HERE = Path(__file__).resolve().parent
SEEDS = (42, *range(1, 10))


def adjusted(pvalues):
    # Adjust only genes with a valid test in this seed. A missing test counts as no hit.
    tested = pvalues.dropna()
    if tested.empty or not tested.between(0, 1).all():
        raise ValueError(f'No valid tests or invalid p-values for seed {pvalues.name}.')
    q = multipletests(tested, method='fdr_bh')[1]
    return pd.Series(q, index=tested.index).reindex(pvalues.index)


def call_degs(folder):
    genes = pd.Index((folder / 'genes.txt').read_text().splitlines())
    if not genes.is_unique:
        raise ValueError(f'Duplicate gene IDs in {folder}.')
    tests = {}
    for seed in SEEDS:
        path = folder / f'pattern_test_seed_{seed}.csv'
        test = pd.read_csv(path, index_col=0)['pvalue']
        if not test.index.equals(genes):
            raise ValueError(f'Gene IDs or order in {path} do not match genes.txt.')
        tests[seed] = test
    p = pd.DataFrame(tests)
    q = p.apply(adjusted)
    n = (q < 0.05).sum(axis=1)
    calls = pd.DataFrame({'n_seeds_significant': n, 'deg': n >= 5, 'median_pvalue': p.median(axis=1)})
    return (calls.join(q.add_prefix('q_seed_')).rename_axis('gene')
            .sort_values(['n_seeds_significant', 'median_pvalue'], ascending=[False, True]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output_dir', type=Path, default=HERE / 'results')
    root = parser.parse_args().output_dir
    tables = root / 'tables'
    tables.mkdir(parents=True, exist_ok=True)
    for dataset in ('setty', 'persad'):
        calls = call_degs(root / 'tradeseq' / dataset)
        calls.to_csv(tables / f'deg_calls_{dataset}.csv')
        print(f'{dataset}: {calls.deg.sum()} DEGs')


if __name__ == '__main__':
    main()
