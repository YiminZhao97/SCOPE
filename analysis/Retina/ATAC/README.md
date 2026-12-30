# Wohlschlegel retina ATAC preprocessing and SCOPE analysis

We analyzed 5,412 cells from the [day 59 human retina sample](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM7864383).
The repository includes the processed ATAC counts, peak–gene correlations
for three genes and the PeakVI estimates used by SCOPE.

## Workflow

Run these commands from `analysis/Retina/ATAC/`. Complete the
[RNA workflow](../RNA/README.md#workflow) before step 3. The joint analysis
requires R with the `Iso` package (tested with R 4.4.2 and `Iso` 0.0.21).

```bash
python preprocess/prepare_data.py
python SCOPE-Retina-ATAC.py
python downstream_analysis/priming_analysis.py
```

| Step | Input | Output |
|---|---|---|
| 1. [Prepare the ATAC input](preprocess/prepare_data.py) | [Counts and cell annotations](data/retina_atac.h5ad), [peak–gene correlations](data/enhancer_links.csv) and [PeakVI estimates](data/retina_peakvi.h5ad) | `data/retina_atac_scope.h5ad` and `data/atac_umap.csv` |
| 2. [Run SCOPE](SCOPE-Retina-ATAC.py) | `data/retina_atac_scope.h5ad` | `results/data_complete_results.h5ad` and `results/conformal_result.pkl` |
| 3. [Compare RNA and ATAC](downstream_analysis/priming_analysis.py) | Both SCOPE files from each modality, `atac_umap.csv`, `enhancer_links.csv`, [cone peak–gene pairs](downstream_analysis/data/cone_peak_gene_pairs.csv) and [MAGIC-imputed PRDM1 expression](downstream_analysis/data/prdm1_magic.csv) | CSVs in `results/tables/` and Fig. 5g–l and supplementary curves in `results/figures/` |

Use `--input_data` and `--output_dir` for custom paths in steps 1 and 2.
Step 3 accepts `--rna_results`, `--atac_results`, `--coords` for
`atac_umap.csv` and `--output_dir`.

## Preprocessing and SCOPE inputs

1. **Peak selection.** Of 134,694 MACS2 peaks, 21,164 had nonzero counts in
   at least 270 cells (`int(0.05 * 5412)`). We also retained 29 peaks with
   a correlation of at least 0.1 with OTX2, PRDM1 or ATOH7. Of these,
   27 fell below the accessibility cutoff, bringing the total to 21,191 peaks.
2. **PeakVI.** We [fit PeakVI](preprocess/run_peakvi.py) to the counts
   for all 5,412 cells and 21,191 peaks. The supplied file contains the
   ordered peak IDs, the 12-dimensional embedding and imputed accessibility
   for the 29 peaks used in the three sums below. To fit PeakVI from
   counts, run `python preprocess/run_peakvi.py` and pass
   `--peakvi_data data/retina_peakvi_fit.h5ad` to step 1.
3. **Classification features.** We kept the observed counts for 21,162
   individual peaks. We replaced the other 29 peaks with three features
   by summing their PeakVI-imputed accessibility per cell. OTX2 contributed
   12 peaks, PRDM1 contributed 5 and ATOH7 contributed 12.
4. **Cells and graph.** We excluded 321 MuG and 16 BIP cells and used the
   remaining 5,075 cells' PeakVI coordinates to build the graph. CON, HRZ
   and RGC supplied 2,329 initial labels. We matched the study's
   `ATAC_pseudotime` values to the ATAC cells by barcode and copied them
   into `obs["palantir_pseudotime"]` to recruit the other 2,746 cells.
   The [notebook](preprocess/explore_atac.ipynb) shows peak counts, cell
   types and ATAC pseudotime before and after cell filtering.

## Joint RNA and ATAC analysis

- **Fig. 5g–i.** We plotted cell types on the ATAC UMAP. For Fig. 5h, we
  grouped cells by each modality's recruitment iterations (1–39). Bars show
  the mean prediction set size across cells in each bin. Error bars show
  the quartiles of the per-iteration means. The composition strip uses RNA
  recruitment. For Fig. 5i, we matched cells by barcode and averaged the
  RNA minus ATAC set size over 30 neighbours on the ATAC UMAP, including
  the cell itself.
- **Fig. 5j and 5l.** We used the CON classifier's feature importances.
  For TFs with individually matched peaks, we averaged their importances
  at each iteration. We scaled each trajectory by its maximum and fit
  [a unimodal curve](downstream_analysis/ufit_modes.R). The apex is the
  fitted mode on SCOPE's 0–38 iteration index. We called a TF primed
  when the enhancer apex minus the gene apex exceeded one iteration.
  This compares recruitment indices across the two modality-specific orders.
- **Fig. 5k.** We summed the five PRDM1 peak estimates within each
  cell. We scaled this sum to 0–1 across 5,412 ATAC cells and separately
  scaled MAGIC-imputed PRDM1 expression to 0–1 across 5,075 RNA cells.
  We coloured cells labelled CON or with CON in their RNA prediction set.
