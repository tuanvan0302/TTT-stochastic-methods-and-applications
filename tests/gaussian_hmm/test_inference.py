import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.gaussian_hmm.config import HMMConfig
from src.gaussian_hmm.inference import build_inference_tables


class GaussianHMMInferenceTests(unittest.TestCase):
    def test_inference_tables_keep_row_count_and_probabilities(self):
        config = HMMConfig(
            config_path=Path("configs/hmm.yaml"),
            project_root=Path("."),
            data_path=Path("data.csv"),
            metadata_path=None,
            feature_columns=["x_z"],
            date_column="Date",
            split_column="split",
            fold_column="walk_forward_fold",
            price_column="Close",
            return_column="log_return",
            volatility_column="volatility_20",
            volume_column="Volume",
            train_splits=["train"],
            validation_splits=["validation"],
            final_fit_splits=["train", "validation"],
            n_components=[2],
            covariance_types=["diag"],
            seeds=[0],
            n_iter=10,
            tol=0.01,
            min_covar=0.001,
            algorithm="viterbi",
            init_params="stmc",
            params="stmc",
            primary_metric="bic",
            minimum_state_share=0.01,
            walk_forward_train_mode="expanding",
            model_dir=Path("models"),
            tables_dir=Path("tables"),
            figures_dir=Path("figures"),
            best_model_file="best.pkl",
            training_summary_file="training.json",
            model_selection_file="selection.csv",
            state_sequence_file="states.csv",
            posterior_file="posterior.csv",
            transition_matrix_file="transition.csv",
            empirical_transition_matrix_file="empirical_transition.csv",
            state_summary_file="summary.csv",
            walk_forward_file="walk.csv",
        )
        df = pd.DataFrame(
            {
                "Date": pd.to_datetime(["2020-01-01", "2020-01-02"]),
                "split": ["train", "test"],
                "walk_forward_fold": [np.nan, 1],
                "Close": [10.0, 11.0],
                "log_return": [0.0, 0.1],
                "volatility_20": [0.02, 0.03],
                "Volume": [1000, 1200],
            }
        )
        states = np.array([0, 1])
        posterior = np.array([[0.8, 0.2], [0.1, 0.9]])

        state_table, posterior_table = build_inference_tables(df, states, posterior, config)

        self.assertEqual(len(state_table), len(df))
        self.assertEqual(len(posterior_table), len(df))
        self.assertAlmostEqual(state_table["state_probability"].sum(), 1.7)
        self.assertTrue(np.allclose(posterior_table.filter(like="posterior_state_").sum(axis=1), 1.0))


if __name__ == "__main__":
    unittest.main()
