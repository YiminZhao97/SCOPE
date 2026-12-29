"""Exercise preprocessing and the public SCOPE API without external data."""
import pickle
import tempfile
import unittest
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import palantir
import scanpy as sc

from main import SCOPE


class PalantirScopeTests(unittest.TestCase):
    def test_preprocessing_to_predictions(self):
        # A small numerical fixture with two labelled ends and 60 unknown cells.
        rng = np.random.default_rng(42)
        x = np.linspace(-1, 1, 120)
        rates = np.exp(1 + np.outer(x, np.linspace(-2, 2, 32)))
        data = ad.AnnData(rng.poisson(rates).astype(np.float32))
        data.obs_names = [f"cell_{i}" for i in range(data.n_obs)]
        data.obs["terminal_state_cluster"] = ["A"] * 30 + ["TBD"] * 60 + ["B"] * 30
        unknown = data.obs_names[data.obs["terminal_state_cluster"] == "TBD"]

        sc.pp.normalize_total(data)
        sc.pp.log1p(data)
        sc.pp.pca(data, n_comps=10, random_state=42)
        palantir.utils.run_diffusion_maps(data, n_components=5, seed=42)
        palantir.utils.determine_multiscale_space(data, n_eigs=4)
        # Explicit terminals exercise Palantir's assignment of fate probabilities.
        terminals = pd.Series({"cell_0": "A", "cell_119": "B"})
        palantir.core.run_palantir(
            data, "cell_60", terminal_states=terminals, num_waypoints=60,
            knn=15, n_jobs=1, seed=42,
        )
        self.assertTrue(np.isfinite(data.obs["palantir_pseudotime"]).all())
        probabilities = np.asarray(data.obsm["palantir_fate_probabilities"])
        self.assertEqual(probabilities.shape, (120, 2))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-5)

        model = SCOPE(
            data, use_X=True, latent_key="X_pca", recruitment_size=10,
            initial_trees=20, trees_per_iteration=5,
        )
        model.prepare_data().initialize_conformal_result().build_graph()
        model.initialize_classifiers().run_all()
        with tempfile.TemporaryDirectory() as directory:
            model.save_results(directory)
            saved = ad.read_h5ad(Path(directory) / "data_complete_results.h5ad")
            with (Path(directory) / "conformal_result.pkl").open("rb") as handle:
                result = pickle.load(handle)

        self.assertTrue(saved.obs["visit"].eq(1).all())
        self.assertEqual(len(result["qhat"]), 6)
        self.assertTrue(np.isfinite(result["qhat"]).all())
        predictions = result["prediction_set"]["prediction_set"]
        self.assertCountEqual(predictions.index, unknown)
        self.assertTrue(all(labels and labels <= {"A", "B"} for labels in predictions))


if __name__ == "__main__":
    unittest.main()
