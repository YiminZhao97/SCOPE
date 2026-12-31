"""Run the three Setty Slingshot comparisons from the marrow count matrix."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from pyslingshot import Slingshot

HERE = Path(__file__).resolve().parent
COUNTS = HERE.parents[1] / "analysis/Setty/data/marrow_sample_scseq_counts.h5ad"
# Use the same reference cells as in analysis/Setty/preprocess/run_leiden_palantir.py.
ANCHORS = {
    "start": "Run5_164698952452459",
    "DC": "Run5_131097901611291",
    "Mono": "Run5_134936662236454",
    "Ery": "Run4_200562869397916",
}
RESOLUTIONS = (0.15, 0.25, 1.0)


def prepare(path):
    data = sc.read_h5ad(path)
    missing = set(ANCHORS.values()).difference(data.obs_names)
    if missing or not data.obs_names.is_unique or data.shape != (4142, 16106):
        raise ValueError("Expected the full 4,142 × 16,106 Setty count matrix with unique cell IDs "
                         f"and all four reference cells. Missing IDs: {sorted(missing)}")
    data.var_names_make_unique()
    sc.pp.normalize_total(data, target_sum=1e4)
    sc.pp.log1p(data)
    sc.pp.highly_variable_genes(data)
    sc.tl.pca(data, svd_solver="arpack", random_state=0)
    sc.pp.neighbors(data, n_neighbors=10, n_pcs=40, random_state=0)
    return data


def fit(data, resolution, out):
    key = f"leiden_{resolution:g}"
    labels = data.obs[key].astype(int)
    anchors = {name: int(labels.loc[cell]) for name, cell in ANCHORS.items()}
    if len(set(anchors.values())) != len(anchors):
        raise ValueError(f"Reference cells share a cluster at resolution {resolution}: {anchors}")

    # The 0.15 analysis lets the MST determine the leaves. In the other two
    # analyses, put constrained leaves last so PySlingshot's reduced MST
    # indexes the same nonterminal nodes before and after removing leaves.
    ends = [] if resolution == 0.15 else sorted(anchors[k] for k in ("DC", "Mono", "Ery"))
    order = sorted(set(labels) - set(ends)) + ends
    codes = pd.Categorical(labels, categories=order).codes.astype(int)
    leaves = list(range(len(order) - len(ends), len(order)))
    xy = data.obsm["X_umap"]
    model = Slingshot(xy, cluster_labels_onehot=np.eye(len(order))[codes],
                      start_node=order.index(anchors["start"]), end_nodes=leaves)

    fig, axes = plt.subplots(2, 2, figsize=(11, 10))
    np.random.seed(0)  # Cell projections shown on the lineage panel.
    model.fit(num_epochs=1, debug_axes=axes)
    paths = [[order[i] for i in lineage] for lineage in model.lineages]
    if set().union(*map(set, paths)) != set(order) or not set(ends).issubset(p[-1] for p in paths):
        raise RuntimeError(f"Incomplete Slingshot tree at resolution {resolution}: {paths}")
    time = model.unified_pseudotime
    if not np.isfinite(time).all():
        raise RuntimeError(f"Nonfinite pseudotime at resolution {resolution}")

    # Keep the original Leiden IDs in every plot and table.
    for text in axes[0, 0].get_legend().get_texts():
        text.set_text(str(order[int(text.get_text())]))
    for text, path in zip(axes[0, 1].get_legend().get_texts(), paths, strict=True):
        text.set_text(" → ".join(map(str, path)))
    for ax, title in zip(axes.flat, ["Minimum spanning tree", "Lineages",
                                    "Initial curves", "Fitted curves"]):
        ax.set(title=title, xlabel="UMAP 1", ylabel="UMAP 2")
    fig.tight_layout()
    out.mkdir(exist_ok=True, parents=True)
    fig.savefig(out / "slingshot.png", dpi=300)
    fig.savefig(out / "slingshot.pdf")
    plt.close(fig)

    cells = pd.DataFrame({"leiden": labels, "umap1": xy[:, 0], "umap2": xy[:, 1],
                          "pseudotime": time}, index=data.obs_names)
    cells["reference_cell"] = cells.index.map({v: k for k, v in ANCHORS.items()}).fillna("")
    cells.to_csv(out / "cells.csv", index_label="cell_id")
    pd.DataFrame([(i, j, c) for i, path in enumerate(paths) for j, c in enumerate(path)],
                 columns=["lineage", "step", "leiden"]).to_csv(out / "lineages.csv", index=False)
    print(f"Resolution {resolution:g}, {len(order)} clusters, {anchors}, paths {paths}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_data", type=Path, default=COUNTS)
    parser.add_argument("--output_dir", type=Path, default=HERE / "results")
    parser.add_argument("--resolution", type=float, choices=RESOLUTIONS, help="Default: all three")
    args = parser.parse_args()
    if not args.input_data.is_file():
        parser.error(f"Missing {args.input_data}. See the Setty README or pass --input_data.")
    resolutions = RESOLUTIONS if args.resolution is None else [args.resolution]
    data = prepare(args.input_data)
    for res in resolutions:
        sc.tl.leiden(data, resolution=res, random_state=0, n_iterations=-1,
                     key_added=f"leiden_{res:g}")
    for res in resolutions:
        # The high-resolution script recomputed neighbors before UMAP,
        # after assigning Leiden clusters on the original 10-neighbor graph.
        if res == 1:
            sc.pp.neighbors(data, n_neighbors=15, n_pcs=50, random_state=0)
        if res == resolutions[0] or res == 1:
            sc.tl.umap(data, random_state=0)
        fit(data, res, args.output_dir / f"res_{res:g}")


if __name__ == "__main__":
    main()
