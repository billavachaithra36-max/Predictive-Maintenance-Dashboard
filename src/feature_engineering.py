"""Create point-in-time engine features from raw cycle-by-cycle readings."""

from __future__ import annotations

import pandas as pd

from src.preprocessing import clean_dataframe

ROLLING_SENSORS = ("sensor_2", "sensor_3", "sensor_4", "sensor_7", "sensor_11", "sensor_12", "sensor_15", "sensor_20", "sensor_21")
SETTING_COLUMNS = ("op_setting_1", "op_setting_2", "op_setting_3")


def build_features(frame: pd.DataFrame, rolling_window: int = 5) -> pd.DataFrame:
    """Build current, trailing-window, and cycle-difference features per engine."""
    if rolling_window < 1:
        raise ValueError("rolling_window must be at least 1.")
    required = {"unit_id", "time_cycles", *SETTING_COLUMNS}
    if not required.issubset(frame.columns):
        raise ValueError(f"Feature generation requires these columns: {', '.join(sorted(required))}.")

    clean = clean_dataframe(frame).sort_values(["unit_id", "time_cycles"]).reset_index(drop=True)
    sensor_columns = [column for column in clean.columns if column.startswith("sensor_")]
    if not sensor_columns:
        raise ValueError("No sensor columns were found in the input data.")

    features = clean[["unit_id", "time_cycles", *SETTING_COLUMNS, *sensor_columns]].copy()
    grouped = clean.groupby("unit_id", sort=False)
    features["cycle_delta"] = grouped["time_cycles"].diff().fillna(0)
    for sensor in ROLLING_SENSORS:
        if sensor not in sensor_columns:
            continue
        features[f"{sensor}_delta"] = grouped[sensor].diff().fillna(0)
        rolling = grouped[sensor].transform(lambda values: values.rolling(rolling_window, min_periods=1).mean())
        features[f"{sensor}_mean_{rolling_window}"] = rolling
        spread = grouped[sensor].transform(lambda values: values.rolling(rolling_window, min_periods=2).std())
        features[f"{sensor}_std_{rolling_window}"] = spread.fillna(0)
    return features


def feature_columns(features: pd.DataFrame) -> list[str]:
    """Return model inputs, excluding identifiers and cycle labels."""
    return [column for column in features.columns if column not in {"unit_id"}]