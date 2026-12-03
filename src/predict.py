"""Prediction helpers shared by the dashboard and unit tests."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

from src.feature_engineering import build_features


def predict_rul(model_bundle: dict[str, Any], engine_history: pd.DataFrame, cycle: int | None = None) -> float:
    """Predict non-negative RUL for an engine at its latest available selected cycle."""
    if not isinstance(model_bundle, dict) or "model" not in model_bundle:
        raise ValueError("The saved model bundle is invalid or does not contain a model.")
    if engine_history.empty:
        raise ValueError("Engine history is empty; provide at least one sensor reading.")
    history = engine_history.sort_values("time_cycles")
    if cycle is not None:
        history = history[history["time_cycles"] <= cycle]
        if history.empty:
            raise ValueError("The selected cycle is earlier than the first available engine reading.")

    features = build_features(history)
    latest = features.tail(1)
    expected_columns = model_bundle.get("feature_columns")
    if expected_columns:
        absent = sorted(set(expected_columns) - set(latest.columns))
        if absent:
            raise ValueError(f"Engine readings are missing model feature(s): {', '.join(absent)}.")
        latest = latest[expected_columns]
    prediction = float(model_bundle["model"].predict(latest)[0])
    if not math.isfinite(prediction):
        raise ValueError("The model returned a non-finite RUL prediction.")
    return max(0.0, prediction)