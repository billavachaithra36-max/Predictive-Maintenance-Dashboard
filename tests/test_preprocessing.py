import pandas as pd
import pytest

from src.preprocessing import add_rul_labels, clean_dataframe


def test_add_rul_labels_uses_each_engine_final_cycle():
    readings = pd.DataFrame({"unit_id": [1, 1, 2, 2], "time_cycles": [1, 4, 2, 7]})

    result = add_rul_labels(readings)

    assert result["RUL"].tolist() == [3, 0, 5, 0]


def test_clean_dataframe_fills_missing_and_infinite_values():
    readings = pd.DataFrame({"sensor_1": [2.0, float("nan"), float("inf")]})

    result = clean_dataframe(readings)

    assert result["sensor_1"].tolist() == [2.0, 2.0, 2.0]


def test_clean_dataframe_drops_rows_with_missing_engine_keys():
    readings = pd.DataFrame(
        {"unit_id": [1.0, float("nan")], "time_cycles": [1.0, 2.0], "sensor_1": [4.0, 8.0]}
    )

    result = clean_dataframe(readings)

    assert result[["unit_id", "time_cycles", "sensor_1"]].values.tolist() == [[1.0, 1.0, 4.0]]


def test_add_rul_labels_requires_engine_and_cycle_columns():
    with pytest.raises(ValueError, match="unit_id"):
        add_rul_labels(pd.DataFrame({"sensor_1": [1.0]}))