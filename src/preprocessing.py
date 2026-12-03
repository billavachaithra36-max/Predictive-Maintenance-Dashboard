"""Small, reusable cleaning and target-building functions."""

from __future__ import annotations

import numpy as np
import pandas as pd


def clean_dataframe(frame: pd.DataFrame) -> pd.DataFrame:
    """Replace infinite values and fill missing numeric values with column medians."""
    if frame.empty:
        raise ValueError("The input dataset is empty.")
    cleaned = frame.copy().replace([np.inf, -np.inf], np.nan)
    key_columns = [column for column in ("unit_id", "time_cycles") if column in cleaned.columns]
    if key_columns:
        cleaned = cleaned.dropna(subset=key_columns)
        if cleaned.empty:
            raise ValueError("No rows remain after removing missing engine IDs or cycle numbers.")
    for column in cleaned.select_dtypes(include="number").columns:
        median = cleaned[column].median()
        cleaned[column] = cleaned[column].fillna(0 if pd.isna(median) else median)
    return cleaned


def add_rul_labels(frame: pd.DataFrame) -> pd.DataFrame:
    """Add uncapped RUL labels using each engine's own observed final cycle."""
    required = {"unit_id", "time_cycles"}
    if not required.issubset(frame.columns):
        raise ValueError("RUL calculation requires 'unit_id' and 'time_cycles' columns.")
    labelled = clean_dataframe(frame)
    final_cycles = labelled.groupby("unit_id")["time_cycles"].transform("max")
    labelled["RUL"] = final_cycles - labelled["time_cycles"]
    return labelled