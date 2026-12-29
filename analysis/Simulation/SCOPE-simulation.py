"""Run SCOPE on the Fig. 2 simulation."""
import argparse
from pathlib import Path
import sys

import anndata as ad

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from main import SCOPE


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_data", type=Path, default=HERE / "data" / "sim.h5ad",
                        help="Simulation H5AD (default is the bundled data/sim.h5ad)")
    parser.add_argument("--output_dir", type=Path, default=HERE / "results" / "sim",
                        help="Directory for both SCOPE outputs (default is results/sim)")
    parser.add_argument("--label_spreading_alpha", type=float, default=0.995)
    parser.add_argument("--omit_tail", type=float, default=0.23)
    parser.add_argument("--iter_graph", type=int, default=100)
    parser.add_argument("--initial_trees", type=int, default=100)
    parser.add_argument("--trees_per_iteration", type=int, default=10)
    parser.add_argument("--n_neighbors", type=int, default=10)
    args = parser.parse_args()

    if not args.input_data.is_file():
        parser.error(f"Missing {args.input_data}. Use data/sim.h5ad or pass --input_data "
                     "with the file created by preprocess/generate_anndata.py.")
    raw = ad.read_h5ad(args.input_data)

    # Match the revision runs. Convert categorical labels to strings so that
    # "TBD" disappears from the classes when only labelled cells are selected.
    obs = raw.obs[["cluster", "pseudotime"]].copy()
    obs["terminal_state_cluster"] = obs["cluster"].astype(str).astype(object)
    obs["palantir_pseudotime"] = obs["pseudotime"].astype(float)

    # PCA used highly variable genes. The classifier uses all 240 genes.
    # Keep the PCA mask separate from the classifier's feature annotations.
    var = raw.var.rename(columns={"highly_variable": "pca_highly_variable"})
    data = ad.AnnData(X=raw.X, obs=obs, var=var)
    data.obsm["X_pca"] = raw.obsm["X_pca"].astype("float32")
    scope = SCOPE(
        data=data, latent_key="X_pca", use_X=True,
        alpha=args.label_spreading_alpha, omit_tail=args.omit_tail,
        iter_graph=args.iter_graph, initial_trees=args.initial_trees,
        trees_per_iteration=args.trees_per_iteration, n_neighbors=args.n_neighbors,
    )
    scope.prepare_data().initialize_conformal_result().build_graph().initialize_classifiers()
    for model in scope.classifiers:
        model.set_params(random_state=42)
    scope.run_all().save_results(str(args.output_dir))
    predictions = scope.conformal_result["prediction_set"]["prediction_set"]
    print(f"{args.input_data.name}: {len(predictions)} predictions, {scope.iteration} iterations, "
          f"mean set size {predictions.map(len).mean():.3f}")


if __name__ == "__main__":
    run()
