# Slingshot on the Setty dataset (Figs. S31–S33)

Use the [SCOPE Python environment](../../README.md#tested-python-environment).
Download [marrow_sample_scseq_counts.h5ad](https://dp-lab-data-public.s3.amazonaws.com/palantir/marrow_sample_scseq_counts.h5ad)
to `analysis/Setty/data/` as described in the [Setty workflow](../../analysis/Setty/README.md).
The only input is the full count matrix with 4,142 cells and 16,106 genes.

Run from `others/Slingshot/`.

```bash
python -m pip install -c ../../requirements.txt pyslingshot==0.1.5 pcurvepy2==0.1.5
python run_slingshot.py
```

[run_slingshot.py](run_slingshot.py) runs all three resolutions. Use
`--resolution 0.25` for a single run. Use `--input_data` to select another
location for the counts and `--output_dir` to change the results directory.
Defaults are relative to the script.

1. Normalize each cell to 10,000 counts, apply log1p, select highly variable
   genes and compute PCA. Build the 10-neighbor graph on 40 PCs.
2. Run Leiden at each resolution on that graph. Compute a two-dimensional
   UMAP for trajectory fitting. For resolution 1, recompute the graph for
   UMAP with 15 neighbors and 50 PCs after clustering. These intermediate
   objects stay in memory.
3. Start the tree in the cluster containing `Run5_164698952452459`. At
   resolutions 0.25 and 1, constrain the clusters containing the DC
   (`Run5_131097901611291`), Mono (`Run5_134936662236454`) and Ery
   (`Run4_200562869397916`) reference cells to be leaves. At 0.15,
   Slingshot infers the leaves. Fit the curves for one epoch.

Cluster numbers can vary with the preprocessing environment. The script
uses cell IDs to locate the reference clusters. It places constrained leaves
last in the internal node order so removing them preserves the indices of
the other nodes. It reports the original numeric Leiden IDs and checks
that every cluster occurs on a fitted path.

| Leiden resolution | Output directory | Clusters | Fitted paths |
|---|---|---:|---:|
| 0.15 | `results/res_0.15/` | 4 | 2 |
| 0.25 | `results/res_0.25/` | 5 | 3 |
| 1 | `results/res_1/` | 12 | 4 |

These counts describe the environment above. Each directory contains
`cells.csv` (cell ID, cluster, UMAP coordinates, unified pseudotime and
reference cell annotation), `lineages.csv` (ordered cluster IDs along
each path), and `slingshot.pdf` and `slingshot.png` (tree, lineages,
initial curves and fitted curves).
