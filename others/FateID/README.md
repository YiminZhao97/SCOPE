# FateID on a four-segment simulation (Fig. S5)

The [supplied simulation](data/simulation.csv.gz) contains 800 cells,
their simulated pseudotimes and 240 gene values. It combines the original
FateID expression matrix (`dat.csv`) and pseudotime vector (`pseudotime.csv`)
in cell order from `cell1` to `cell800`. This realization differs from
the [Fig. 2 simulation](../../analysis/Simulation/README.md).

Run from `others/FateID/` using R 4.4.2 and FateID 0.2.2.

```bash
Rscript -e 'install.packages("remotes", repos = "https://cloud.r-project.org")'
Rscript -e 'remotes::install_version("FateID", version = "0.2.2", repos = "https://cloud.r-project.org", upgrade = "never")'
Rscript run_fateid.R
```

1. [run_fateid.R](run_fateid.R) computes the first two PCs and fits
   eight k-means clusters to the cell-by-gene matrix (seed 17).
2. Transpose the matrix for `FateID::fateBias` and use clusters 1, 7
   and 8 as targets (seed 12345). These clusters contain 250 initial
   cells. The remaining 550 cells are ordered by recruitment.
3. Plot recruitment order, simulated pseudotime, clusters and fate
   bias for each target. Initial cells are gray in the recruitment plot.

The script writes `results/fateid.pdf`, `results/fateid.png` and
`results/fateid.csv`. The table includes the PC coordinates, cluster,
initial-cell flag, simulated pseudotime, recruitment rank and order
scaled to [0, 1], and the three fate probabilities (`t1`, `t7`, `t8`).
Recruitment rank and order are blank for the initial cells.

The defaults are relative to the script. To change both paths, pass
the input CSV and output directory as consecutive arguments to
`Rscript run_fateid.R`. The script generates the clustering in memory.
