"""Plot the three dyngen panels from the cell-level source table."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_data", type=Path, default=HERE / "data/fig_s1.csv")
    parser.add_argument("--output_dir", type=Path, default=HERE / "results")
    args = parser.parse_args()
    if not args.input_data.is_file():
        parser.error(f"Missing panel data: {args.input_data}")
    table = pd.read_csv(args.input_data, index_col="cell_id")
    terminal = table.segment.isin(["sC", "sD"])
    if (not table.index.is_unique or len(table) != 1000 or
            not np.isfinite(table[["PC1", "PC2", "palantir_pseudotime"]]).all().all() or
            not table.segment.isin(["sA", "sB", "sBmid", "sC", "sD"]).all() or
            not table.set_size.isna().equals(terminal) or
            not table.set_size[~terminal].isin([1, 2]).all()):
        parser.error("Check cell IDs, coordinates, segments and prediction set sizes in the panel table.")

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), layout="constrained")
    for ax, title in zip(axes, ["a   Segment", "b   Palantir pseudotime", "c   Prediction set size"]):
        ax.set(xlabel="PC1", ylabel="PC2", title=title)
        ax.set_xticks([])
        ax.set_yticks([])
    for segment in ["sA", "sB", "sBmid", "sC", "sD"]:
        group = table[table.segment == segment]
        axes[0].scatter(group.PC1, group.PC2, s=14, label=segment)
    axes[0].legend(frameon=False, loc="upper right")
    points = axes[1].scatter(table.PC1, table.PC2, s=14, c=table.palantir_pseudotime, cmap="Spectral_r")
    fig.colorbar(points, ax=axes[1], shrink=0.75)
    for label, mask, color in [("1", table.set_size == 1, "#efcfc9"),
                               ("2", table.set_size == 2, "#ba698c"),
                               ("Labeled", terminal, "#7a7a7a")]:
        axes[2].scatter(table.PC1[mask], table.PC2[mask], s=17, color=color, label=label,
                        edgecolors="white", linewidth=0.25)
    axes[2].legend(frameon=False, loc="upper right")
    args.output_dir.mkdir(exist_ok=True, parents=True)
    fig.savefig(args.output_dir / "fig_s1.pdf")
    fig.savefig(args.output_dir / "fig_s1.png", dpi=250)
    plt.close(fig)


if __name__ == "__main__":
    main()
