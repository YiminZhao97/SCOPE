"""Prepare the dyngen simulation and estimate Palantir pseudotime."""
import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import palantir
import pandas as pd
import scanpy as sc
from scipy.sparse import csc_matrix

HERE = Path(__file__).resolve().parent
INPUT = HERE / "data/dyngen.csv.gz"
OUTPUT = HERE / "results/dyngen_after_palantir.h5ad"
ANCHORS = {"sA": "cell466", "sC": "cell855", "sD": "cell170"}


def prepare(path):
    frame = pd.read_csv(path, index_col="cell_id", float_precision="round_trip")
    obs = frame[["segment", "sim_time"]].copy()
    counts = frame.drop(columns=obs.columns)
    if counts.shape != (1000, 135) or not obs.index.is_unique or obs.isna().any().any():
        raise ValueError("Expected 1,000 unique cells with simulation times, segments and 135 genes.")
    x = counts.to_numpy(dtype=np.float32)
    if not np.isfinite(x).all() or (x < 0).any() or not np.isfinite(obs.sim_time).all() or obs.sim_time.max() <= 0:
        raise ValueError("Invalid counts or simulation times.")
    obs["pseudotime"] = obs.sim_time / obs.sim_time.max()
    data = ad.AnnData(csc_matrix(x), obs=obs, var=pd.DataFrame(index=counts.columns))
    sc.pp.normalize_total(data)
    sc.pp.log1p(data)
    sc.pp.highly_variable_genes(data, n_top_genes=135)
    sc.tl.pca(data, random_state=0)
    sc.pp.neighbors(data, random_state=0)
    return data


def run_palantir(data, anchors):
    for segment, cell in anchors.items():
        if cell not in data.obs_names or data.obs.loc[cell, "segment"] != segment:
            raise ValueError(f"Expected {cell} in {segment}. Check the start and endpoints for this simulation.")
    terminals = pd.Series(["sC", "sD"], index=[anchors["sC"], anchors["sD"]])
    data.obs["terminal_cell"] = np.where((data.obs.sim_time >= 1000) |
                                         data.obs_names.isin(terminals.index), "terminal", "Other")
    palantir.utils.run_diffusion_maps(data, n_components=5)
    palantir.utils.determine_multiscale_space(data)
    palantir.core.run_palantir(data, anchors["sA"], num_waypoints=300, terminal_states=terminals)
    data.uns["palantir_reference_cells"] = anchors.copy()
    if not np.isfinite(data.obs["palantir_pseudotime"]).all():
        raise ValueError("Palantir did not return a finite pseudotime for every cell.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_data", type=Path, default=INPUT)
    parser.add_argument("--output_data", type=Path, default=OUTPUT)
    parser.add_argument("--start_cell", default=ANCHORS["sA"])
    parser.add_argument("--sc_cell", default=ANCHORS["sC"])
    parser.add_argument("--sd_cell", default=ANCHORS["sD"])
    args = parser.parse_args()
    if not args.input_data.is_file():
        parser.error(f"Missing {args.input_data}. See the dyngen README.")
    if args.input_data.resolve() == args.output_data.resolve():
        parser.error("Input and output must have different paths.")
    data = prepare(args.input_data)
    run_palantir(data, {"sA": args.start_cell, "sC": args.sc_cell, "sD": args.sd_cell})
    args.output_data.parent.mkdir(parents=True, exist_ok=True)
    data.write_h5ad(args.output_data)
    print(f"Wrote {data.n_obs} cells to {args.output_data}")


if __name__ == "__main__":
    main()
