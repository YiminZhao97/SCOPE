"""Regression checks for prediction-set membership during RF training."""
import unittest

import anndata as ad
import numpy as np
import pandas as pd

from main.scope import SCOPE, set_binary_label_rf


class RandomForestLabelTests(unittest.TestCase):
    def test_binary_membership_is_preserved(self):
        expected = np.array([
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 1, 0],
            [1, 1, 1],
        ])
        labels = pd.DataFrame(expected, columns=['A', 'B', 'C'])
        original = labels.copy(deep=True)

        actual = np.column_stack(set_binary_label_rf(labels))

        np.testing.assert_array_equal(actual, expected)
        pd.testing.assert_frame_equal(labels, original)

    def test_updated_soft_labels_retain_prediction_set_membership(self):
        data = ad.AnnData(
            X=np.zeros((6, 2)),
            obs=pd.DataFrame({
                'terminal_state_cluster': ['A', 'B', 'C', 'TBD', 'TBD', 'TBD'],
                'palantir_pseudotime': [1.0, 1.0, 1.0, .5, .4, .3],
            }, index=['a', 'b', 'c', 'ab', 'bc', 'abc']),
        )
        data.obsm['X_pca'] = np.zeros((6, 2))
        scope = SCOPE(data, use_X=True, latent_key='X_pca').prepare_data()
        predicted_cells = ['ab', 'bc', 'abc']
        probabilities = pd.DataFrame(
            [[.7, .2, .1], [.1, .6, .3], [.2, .3, .5]],
            index=predicted_cells, columns=['A', 'B', 'C'],
        )
        scope._update_labels(predicted_cells, [[0, 1], [1, 2], [0, 1, 2]], probabilities)
        y_train = data[predicted_cells].obsm['dummy_label'].copy()
        before_conversion = y_train.copy(deep=True)

        actual = np.column_stack(set_binary_label_rf(y_train))

        np.testing.assert_array_equal(actual, [[1, 1, 0], [0, 1, 1], [1, 1, 1]])
        np.testing.assert_allclose(y_train, [[7/9, 2/9, 0], [0, 2/3, 1/3], [.2, .3, .5]])
        pd.testing.assert_frame_equal(y_train, before_conversion)


if __name__ == '__main__':
    unittest.main()
