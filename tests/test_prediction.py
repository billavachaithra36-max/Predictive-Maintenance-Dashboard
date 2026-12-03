import pandas as pd
import pytest

from src.data_loader import RAW_COLUMNS
from src.predict import predict_rul


class ConstantModel:
    def __init__(self, value: float):
        self.value = value

    def predict(self, features):
        return [self.value] * len(features)


def make_engine_history() -> pd.DataFrame:
    row = [1.0, 1.0, 0.1, 0.2, 100.0, *[float(index) for index in range(1, 22)]]
    second_row = row.copy()
    second_row[1] = 2.0
    second_row[5] = 3.0
    return pd.DataFrame([row, second_row], columns=RAW_COLUMNS)


def test_predict_rul_returns_model_prediction():
    model = ConstantModel(12.5)
    bundle = {"model": model, "feature_columns": ["time_cycles", "op_setting_1", "op_setting_2", "op_setting_3", *[f"sensor_{index}" for index in range(1, 22)]]}

    assert predict_rul(bundle, make_engine_history()) == 12.5


def test_predict_rul_never_returns_negative_cycles():
    bundle = {"model": ConstantModel(-3.0)}

    assert predict_rul(bundle, make_engine_history()) == 0.0


def test_predict_rul_rejects_empty_history():
    with pytest.raises(ValueError, match="empty"):
        predict_rul({"model": object()}, pd.DataFrame())