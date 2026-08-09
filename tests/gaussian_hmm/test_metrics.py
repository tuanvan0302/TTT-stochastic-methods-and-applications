import math
import unittest

import numpy as np

from src.gaussian_hmm.metrics import (
    count_hmm_parameters,
    empirical_transition_matrix,
    expected_durations,
    information_criteria,
)


class GaussianHMMMetricsTests(unittest.TestCase):
    def test_count_parameters_for_diag_covariance(self):
        self.assertEqual(count_hmm_parameters(3, 4, "diag"), 3 - 1 + 3 * 2 + 3 * 4 + 3 * 4)

    def test_information_criteria(self):
        aic, bic = information_criteria(log_likelihood=-100.0, n_samples=50, n_parameters=10)
        self.assertAlmostEqual(aic, 220.0)
        self.assertAlmostEqual(bic, 200.0 + math.log(50) * 10)

    def test_expected_duration_handles_absorbing_state(self):
        durations = expected_durations(np.array([[0.5, 0.5], [0.0, 1.0]]))
        self.assertAlmostEqual(durations[0], 2.0)
        self.assertTrue(math.isinf(durations[1]))

    def test_empirical_transition_matrix_rows_sum_when_observed(self):
        matrix = empirical_transition_matrix([0, 0, 1, 1, 0], n_components=2)
        self.assertAlmostEqual(matrix[0].sum(), 1.0)
        self.assertAlmostEqual(matrix[1].sum(), 1.0)
        self.assertAlmostEqual(matrix[0, 0], 0.5)
        self.assertAlmostEqual(matrix[0, 1], 0.5)


if __name__ == "__main__":
    unittest.main()
