"""Data loading helpers scoped to the Gaussian HMM experiment."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from src.gaussian_hmm.config import HMMConfig

# Load data which has been processed and saved to a CSV file. The function checks for the existence of the file and validates that all required columns are present. It also converts the date column to datetime format and ensures the fold column is numeric.
def load_market_data(config: HMMConfig) -> pd.DataFrame:
    """Load the shared processed dataset without modifying it."""

    if not config.data_path.exists():
        raise FileNotFoundError(f"Processed data file not found: {config.data_path}")

    df = pd.read_csv(config.data_path)
    required_columns = {
        config.date_column,
        config.split_column,
        config.fold_column,
        config.price_column,
        config.return_column,
        config.volatility_column,
        config.volume_column,
        *config.feature_columns,
    }
    missing = sorted(required_columns - set(df.columns))
    if missing:
        raise ValueError(f"Processed data is missing required columns: {missing}")

    df = df.copy()
    df[config.date_column] = pd.to_datetime(df[config.date_column])
    df[config.fold_column] = pd.to_numeric(df[config.fold_column], errors="coerce")
    df = df.sort_values(config.date_column).reset_index(drop=True)
    return df

# Convert a DataFrame to a feature matrix (numpy array) using specified feature columns. The function checks that the resulting matrix has at least one row and one column, and that all values are finite (no NaN or infinite values).
def feature_matrix(df: pd.DataFrame, feature_columns: Iterable[str]) -> np.ndarray:
    X = df.loc[:, list(feature_columns)].astype(float).to_numpy()
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("Feature matrix must have at least one row and one column.")
    if not np.isfinite(X).all():
        raise ValueError("Feature matrix contains NaN or infinite values.")
    return X

# Split a DataFrame into a subset based on specified split names
def split_frame(df: pd.DataFrame, split_column: str, split_names: Iterable[str]) -> pd.DataFrame:
    split_names = set(split_names)
    return df.loc[df[split_column].isin(split_names)].copy()
