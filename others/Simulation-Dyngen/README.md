# Bifurcating dyngen simulation (Fig. S1)

Use the [SCOPE Python environment](../../README.md#tested-python-environment).
Run the commands below from `others/Simulation-Dyngen/`.

## Plot Fig. S1

```bash
python plot_fig_s1.py
```

[plot_fig_s1.py](plot_fig_s1.py) reads [fig_s1.csv](data/fig_s1.csv) and
writes `results/fig_s1.pdf` and `results/fig_s1.png`. The table contains
the two PCA coordinates, simulated segment, Palantir pseudotime and
prediction set size for each of the 1,000 cells. All panels use PC1 and PC2.

Panel c uses the saved prediction set sizes from the original label
propagation analysis with clamped labels. The 416 labeled sC and sD cells
have blank sizes. Of the 584 cells with predictions, 156 had one fate and
428 had two. The plotting script reads these values directly. The
preprocessing below ends at Palantir and does not refit this model.

## Preprocess the simulated counts

```bash
python run_palantir.py
```

1. [run_palantir.py](run_palantir.py) reads [dyngen.csv.gz](data/dyngen.csv.gz).
   This is the simulated count matrix used for Fig. S1 with three annotation
   columns (`cell_id`, `segment`, `sim_time`). Counts are the sum of mRNA
   and pre-mRNA counts. Segment is the starting milestone of the cell's
   trajectory edge.
2. Normalize each cell to the median total, apply log1p and use all
   135 genes for PCA. Compute the neighbor graph and five diffusion
   components.
3. Run Palantir from `cell466` (sA) with endpoints `cell855` (sC)
   and `cell170` (sD) and 300 waypoints. Write
   `results/dyngen_after_palantir.h5ad`. The `pseudotime` field in
   `obs` is simulation time divided by its maximum. The
   `palantir_pseudotime` field is the estimate.

The [executed notebook](run_palantir.ipynb) runs the same preprocessing
and displays the PCA plots. Use either the notebook or the script.
Both Python scripts accept `--input_data`. Use `--output_data` for
the H5AD file and `--output_dir` for the panel plots. Defaults are
relative to the scripts.

## Optional simulation

[simulate.R](simulate.R) generates a new realization with seed 1.
We tested this step with R 4.4.2 and dyngen 1.0.5.
The model uses 35 transcription factors, 50 target genes and
50 housekeeping genes in ten wild-type simulations. The first run needs
network access for dyngen's reference data. The default cache is
`generated/cache/`. The output directory and cache directory can be
passed as the first and second arguments to the R script.

```bash
Rscript -e 'install.packages("remotes", repos = "https://cloud.r-project.org")'
Rscript -e 'remotes::install_version("dyngen", version = "1.0.5", repos = "https://cloud.r-project.org", upgrade = "never")'
Rscript simulate.R
python run_palantir.py --input_data generated/dyngen.csv.gz --output_data generated/dyngen_after_palantir.h5ad
```

Check the reference cells for a new realization. Use `--start_cell`,
`--sc_cell` and `--sd_cell` to provide their IDs if they change.
The script checks the segment of each selected cell. The supplied Fig. S1
prediction set sizes apply only to the supplied simulation.
