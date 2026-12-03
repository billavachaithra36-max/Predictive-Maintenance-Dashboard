import pandas as pd
import pytest

from src.train_model import validation_snapshot_indices


def test_validation_snapshots_cover_mid_and_late_life_per_engine():
    features = pd.DataFrame(
        {
            "unit_id": [1] * 10 + [2] * 10,
            "time_cycles": list(range(1, 11)) * 2,
        }
    )

    selected = features.loc[validation_snapshot_indices(features)]

    assert selected.groupby("unit_id").size().to_dict() == {1: 3, 2: 3}
    assert all(selected.groupby("unit_id")["time_cycles"].max() < 10)


def test_validation_snapshot_fraction_must_be_valid():
    features = pd.DataFrame({"unit_id": [1, 1], "time_cycles": [1, 2]})

    with pytest.raises(ValueError, match="life_fractions"):
        validation_snapshot_indices(features, (1.2,))