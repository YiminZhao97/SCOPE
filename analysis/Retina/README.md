# Wohlschlegel retina analysis

We analyzed the paired RNA and ATAC measurements from the day 59 human
retina sample in [GSE246169](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE246169).
Both modalities include the same 5,075 cells after filtering.

| Workflow | SCOPE features | Graph coordinates | Recruitment order |
|---|---|---|---|
| [RNA](RNA/README.md) | 2,500 highly variable genes | 50 PCs | `pseudotime` |
| [ATAC](ATAC/README.md) | 21,162 peaks and 3 merged enhancers | 12 PeakVI dimensions | `ATAC_pseudotime` |

Run each workflow through SCOPE, then run the [joint analysis](ATAC/README.md#joint-rna-and-atac-analysis)
to generate Fig. 5g–l and the cone TF screen. The analysis matches cells
by barcode and uses each modality's own recruitment order.
