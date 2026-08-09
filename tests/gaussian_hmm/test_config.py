import tempfile
import unittest
from pathlib import Path

from src.gaussian_hmm.config import load_hmm_config


class GaussianHMMConfigTests(unittest.TestCase):
    def test_load_config_resolves_project_relative_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_dir = root / "configs"
            config_dir.mkdir()
            config_path = config_dir / "hmm.yaml"
            config_path.write_text(
                """
data:
  path: data/processed/sample.csv
features:
  columns: [x_z, y_z]
model_grid:
  n_components: [2]
  covariance_types: [diag]
  seeds: [7]
outputs:
  model_dir: models/gaussian_hmm
  tables_dir: reports/tables/gaussian_hmm
  figures_dir: reports/figures/gaussian_hmm
""",
                encoding="utf-8",
            )

            config = load_hmm_config(config_path)

            self.assertEqual(config.project_root, root)
            self.assertEqual(config.data_path, root / "data/processed/sample.csv")
            self.assertEqual(config.feature_columns, ["x_z", "y_z"])
            self.assertEqual(config.n_components, [2])
            self.assertEqual(config.seeds, [7])


if __name__ == "__main__":
    unittest.main()
