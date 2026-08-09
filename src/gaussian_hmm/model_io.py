"""Persistence helpers for the Gaussian HMM model artifact."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

# Save and load model artifacts using pickle. 
# The artifact is a dictionary containing the trained model and any additional metadata.

def save_model_artifact(path: Path, artifact: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:
        pickle.dump(artifact, file)


def load_model_artifact(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"Model artifact not found: {path}. Run train.py before inference/evaluation."
        )
    with path.open("rb") as file:
        artifact = pickle.load(file)
    if not isinstance(artifact, dict) or "model" not in artifact:
        raise ValueError(f"Invalid Gaussian HMM artifact: {path}")
    return artifact
