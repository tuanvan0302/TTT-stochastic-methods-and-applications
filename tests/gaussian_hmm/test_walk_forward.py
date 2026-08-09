import unittest

import pandas as pd

from src.gaussian_hmm.evaluate import iter_walk_forward_folds


class GaussianHMMWalkForwardTests(unittest.TestCase):
    def test_walk_forward_training_indices_do_not_include_future_rows(self):
        df = pd.DataFrame({"walk_forward_fold": [float("nan"), float("nan"), 1.0, 1.0, 2.0]})

        folds = list(iter_walk_forward_folds(df, "walk_forward_fold"))

        self.assertEqual([fold for fold, _, _ in folds], [1, 2])
        for _, train_index, eval_index in folds:
            self.assertLess(train_index.max(), eval_index.min())


if __name__ == "__main__":
    unittest.main()
