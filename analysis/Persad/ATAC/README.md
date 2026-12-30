# Persad ATAC preprocessing and SCOPE analysis

We fit PeakVI on **37,461 peaks** and imputed accessibility for all of
them. We then selected **793 linked peaks** from the imputed matrix for
SCOPE classification. We used the 13-dimensional embedding from the same
PeakVI fit to construct the SCOPE graph.

## Inputs

Download the SEACells [ATAC counts](https://dp-lab-data-public.s3.amazonaws.com/SEACells-multiome/cd34_multiome_atac.h5ad)
and [peak–gene correlations](https://dp-lab-data-public.s3.amazonaws.com/SEACells-multiome/cd34_multiome_gene_peak_cors.p)
into `analysis/Persad/ATAC/data/`.

Complete [Persad RNA steps 1–2](../RNA/README.md#workflow) for the
Palantir pseudotime used in step 3. Step 5 also requires the SCOPE results
from RNA step 4 and R with the `Iso` package (tested with R 4.4.2 and
`Iso` 0.0.21).

## Workflow

Run these commands from `analysis/Persad/ATAC/`.

```bash
python preprocess/run_peakvi.py
python preprocess/filter_peaks.py
python preprocess/prepare_data.py
python SCOPE-Persad-ATAC.py
python downstream_analysis/priming_analysis.py
```

Steps 1–3 write to `data/`. Steps 4 and 5 write to `results/`.
To reuse a saved PeakVI model, add `--model_dir data/peakvi_model` to step 1.

| Step | Input | Output |
|---|---|---|
| 1. [Fit PeakVI and impute accessibility](preprocess/run_peakvi.py) | `cd34_multiome_atac.h5ad` | `peakvi_model/`, `persad_peakvi.h5ad` and `peak_accessibility.csv` |
| 2. [Select linked peaks](preprocess/filter_peaks.py) | `peak_accessibility.csv` and `cd34_multiome_gene_peak_cors.p` | `kept_peaks.csv` and `gata2_links.csv` |
| 3. [Prepare SCOPE input](preprocess/prepare_data.py) | `persad_peakvi.h5ad`, `kept_peaks.csv` and `../RNA/data/cd34_multiome_rna_palantir_without_cDC_CLP.h5ad` | `persad_atac_linked793.h5ad` |
| 4. [Run SCOPE](SCOPE-Persad-ATAC.py) | `persad_atac_linked793.h5ad` | `data_complete_results.h5ad` and `conformal_result.pkl` |
| 5. [Compare RNA and ATAC](downstream_analysis/priming_analysis.py) | Both files from step 4 for each modality | Six CSVs in `results/tables/` and Fig. 5b and 5e in `results/figures/` |

## Peak selection and SCOPE inputs

1. **PeakVI.** Of 246,113 peaks, 37,452 had nonzero counts in at least
   344 of the 6,881 cells (`int(0.05 * 6881)`). We also retained non-promoter
   peaks whose nearest gene was GATA2, adding nine peaks below the cutoff.
   We fit PeakVI on all 6,881 cells. After imputation, we excluded CLP and
   cDC cells, leaving 6,386 cells.
2. **Peak–gene links.** For each gene, we first selected peaks with
   correlation ≥ 0.5 and applied the Benjamini–Hochberg correction
   to the P values of those peaks within that gene. Of the 2,100 peaks
   linked to at least one gene at adjusted P ≤ 0.05, 793 also passed
   the 344-cell cutoff. Two of these peaks were linked to GATA2.
3. **SCOPE.** We extracted the 793 columns from `obsm["imputed_peaks"]`
   in PeakVI order and kept `obsm["X_PeakVI"]` unchanged. We matched
   RNA pseudotime and UMAP coordinates by cell ID. The initial labels
   were DC (252 pDC cells), Ery (655 cells) and Mono (513 cells).
   The remaining 4,966 cells were unlabelled (`TBD`).

## Prediction sets and GATA2 priming

- **Fig. 5b.** We calculated the mean prediction set size at each
  recruitment iteration. Bars show the median of these means within
  each bin. Error bars show the 25th and 75th percentiles.
- **Fig. 5e.** We divided each Ery importance trajectory by its maximum
  and fit a [unimodal curve](downstream_analysis/ufit_modes.R) to the
  gene and each linked peak separately. Higher recruitment iterations
  correspond to earlier pseudotime. We called a pair primed when the
  peak apex exceeded the gene apex by more than one iteration.

For the optional control, run `python SCOPE-Persad-ATAC.py --shuffle`
and add `--shuffled_results results_shuffled_control` to step 5. This
permutes the rows of the 793-peak matrix while keeping the graph fixed.
