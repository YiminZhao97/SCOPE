"""Evaluate prediction sets for the Fig. 2 simulation."""
import argparse
import csv
from pathlib import Path
import pickle
import sys

import anndata as ad
import pandas as pd

HERE = Path(__file__).resolve().parent


def evaluate(directory):
    data = ad.read_h5ad(directory / "data_complete_results.h5ad")
    with (directory / "conformal_result.pkl").open("rb") as handle:
        predictions = pickle.load(handle)["prediction_set"]["prediction_set"]

    # Each consecutive block of 200 cell IDs belongs to one simulated segment.
    labels = data.obs["cluster"].astype(str)
    segment = pd.Series((labels.index.str.removeprefix("cell").astype(int) - 1) // 200 + 1,
                        index=labels.index)
    if not predictions.index.is_unique or set(predictions.index) != set(labels.index[labels == "TBD"]):
        raise ValueError(f"Predictions do not match the unlabelled cells in {directory}")
    # Fate 1 is on segment 1. Segment 2 can reach both segments 3 and 4.
    coverage = []
    for branch, reachable in [(1, [1]), (3, [2, 3]), (4, [2, 4])]:
        fate = labels[(segment == branch) & (labels != "TBD")].unique().item()
        cells = segment.loc[predictions.index].isin(reachable)
        coverage.append(predictions[cells].map(lambda s: fate in s).mean())
    return [directory.name, len(predictions), f"{predictions.map(len).mean():.3f}",
            *(f"{v:.4f}" for v in coverage)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=HERE / "results" / "sim",
                        help="Result directory produced by SCOPE-simulation.py")
    directory = parser.parse_args().directory
    for name in ("data_complete_results.h5ad", "conformal_result.pkl"):
        if not (directory / name).is_file():
            parser.error(f"Missing {directory / name}. Run SCOPE-simulation.py first, "
                         "then pass its output directory to evaluate.py.")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["run", "unlabelled", "mean_set_size", "fate1", "fate2", "fate3"])
    writer.writerow(evaluate(directory))
