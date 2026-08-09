"""Metrics and tabular summaries for Gaussian HMM outputs."""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np
import pandas as pd

# Count free parameters for a Gaussian HMM given the number of components, features, and covariance type. 
# The function calculates the number of parameters for the initial state probabilities, transition matrix, means, and covariances based on the specified covariance type (spherical, diagonal, full, or tied). It raises a ValueError for unsupported covariance types or non-positive component/feature counts.
def count_hmm_parameters(n_components: int, n_features: int, covariance_type: str) -> int:
    """Count free parameters for a Gaussian HMM."""

    if n_components <= 0 or n_features <= 0:
        raise ValueError("n_components and n_features must be positive.")

    startprob_params = n_components - 1
    transmat_params = n_components * (n_components - 1)
    mean_params = n_components * n_features

    if covariance_type == "spherical":
        covariance_params = n_components
    elif covariance_type == "diag":
        covariance_params = n_components * n_features
    elif covariance_type == "full":
        covariance_params = n_components * n_features * (n_features + 1) // 2
    elif covariance_type == "tied":
        covariance_params = n_features * (n_features + 1) // 2
    else:
        raise ValueError(f"Unsupported covariance_type: {covariance_type}")

    return startprob_params + transmat_params + mean_params + covariance_params

# Calcuate AIC and BIC.s
def information_criteria(
    log_likelihood: float,
    n_samples: int,
    n_parameters: int,
) -> tuple[float, float]:
    if n_samples <= 0:
        raise ValueError("n_samples must be positive.")
    aic = -2.0 * log_likelihood + 2.0 * n_parameters
    bic = -2.0 * log_likelihood + math.log(n_samples) * n_parameters
    return aic, bic

# Calculate expected durations for each state in a Gaussian HMM given the transition matrix.
# Fomular: expected_duration = 1 / (1 - self_transition_probability)
def expected_durations(transition_matrix: np.ndarray) -> np.ndarray:
    self_probs = np.diag(np.asarray(transition_matrix, dtype=float))
    durations = np.empty_like(self_probs)
    for index, probability in enumerate(self_probs):
        durations[index] = math.inf if probability >= 1.0 else 1.0 / (1.0 - probability)
    return durations

# Transition table describes the transition probabilities and expected durations for each state in a Gaussian HMM.
def transition_table(transition_matrix: np.ndarray) -> pd.DataFrame:
    matrix = np.asarray(transition_matrix, dtype=float)
    durations = expected_durations(matrix)
    rows: list[dict[str, float | int]] = []
    for from_state in range(matrix.shape[0]):
        row: dict[str, float | int] = {
            "from_state": from_state,
            "self_transition_probability": matrix[from_state, from_state],
            "expected_duration": durations[from_state],
        }
        for to_state in range(matrix.shape[1]):
            row[f"to_state_{to_state}"] = matrix[from_state, to_state]
        rows.append(row)
    return pd.DataFrame(rows)

# Trasition matrix: A transitional state matrix which is learned from training model.
# Empirical matrix: A transitional state matrix which is calculated from the Viterbi state sequence (prediction).
def empirical_transition_matrix(states: Iterable[int], n_components: int) -> np.ndarray:
    states = np.asarray(list(states), dtype=int)
    counts = np.zeros((n_components, n_components), dtype=float)
    for from_state, to_state in zip(states[:-1], states[1:]):
        if 0 <= from_state < n_components and 0 <= to_state < n_components:
            counts[from_state, to_state] += 1.0

    row_sums = counts.sum(axis=1, keepdims=True)
    probabilities = np.zeros_like(counts)
    with np.errstate(divide="ignore", invalid="ignore"):
        np.divide(counts, row_sums, out=probabilities, where=row_sums > 0)
    probabilities[row_sums[:, 0] == 0] = 0.0
    return probabilities


def state_summary(
    df: pd.DataFrame,
    states: Iterable[int],
    posterior: np.ndarray | None,
    *,
    return_column: str,
    volatility_column: str,
    volume_column: str,
) -> pd.DataFrame:
    work = df.copy()
    work["state"] = np.asarray(list(states), dtype=int)

    if posterior is not None:
        posterior = np.asarray(posterior, dtype=float)
        assigned_probability = posterior[np.arange(len(work)), work["state"].to_numpy()]
        work["assigned_state_probability"] = assigned_probability
    else:
        work["assigned_state_probability"] = np.nan

    total_rows = len(work)
    summaries: list[dict[str, float | int | str]] = []
    for state, group in work.groupby("state", sort=True):
        return_values = group[return_column].astype(float)
        volatility_values = group[volatility_column].astype(float)
        volume_values = group[volume_column].astype(float)
        summaries.append(
            {
                "state": int(state),
                "observations": int(len(group)),
                "share": float(len(group) / total_rows),
                "mean_log_return": float(return_values.mean()),
                "median_log_return": float(return_values.median()),
                "std_log_return": float(return_values.std(ddof=1)) if len(group) > 1 else 0.0,
                "mean_feature_volatility": float(volatility_values.mean()),
                "mean_volume": float(volume_values.mean()),
                "mean_assigned_probability": float(group["assigned_state_probability"].mean()),
            }
        )

    table = pd.DataFrame(summaries)
    if table.empty:
        return table

    table["financial_profile"] = _label_state_profiles(table)
    return table


def _label_state_profiles(table: pd.DataFrame) -> list[str]:
    mean_return = table["mean_log_return"]
    volatility = table["std_log_return"]
    high_return = mean_return.quantile(0.67)
    low_return = mean_return.quantile(0.33)
    high_vol = volatility.quantile(0.67)

    labels: list[str] = []
    for _, row in table.iterrows():
        if row["mean_log_return"] >= high_return and row["std_log_return"] < high_vol:
            labels.append("positive_return")
        elif row["mean_log_return"] <= low_return and row["std_log_return"] >= high_vol:
            labels.append("negative_high_risk")
        elif row["std_log_return"] >= high_vol:
            labels.append("volatile")
        else:
            labels.append("sideways_or_mixed")
    return labels
