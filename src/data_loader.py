"""Read NASA C-MAPSS FD001 files or explicitly requested demo data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "raw"
NASA_DATASET_URL = "https://ti.arc.nasa.gov/c/6/"

RAW_COLUMNS = [
    "unit_id",
    "time_cycles",
    "op_setting_1",
    "op_setting_2",
    "op_setting_3",
    *[f"sensor_{number}" for number in range(1, 22)],
]
REQUIRED_FILES = ("train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt")


class DatasetFilesMissing(FileNotFoundError):
    """Raised when one or more required NASA data files are unavailable."""


def load_dataset(data_dir: Path | str = DEFAULT_DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Load the three FD001 files and return train, test, and test RUL labels."""
    data_path = Path(data_dir)
    missing = [filename for filename in REQUIRED_FILES if not (data_path / filename).is_file()]
    if missing:
        missing_list = ", ".join(missing)
        raise DatasetFilesMissing(
            f"Missing required dataset file(s): {missing_list}. Place all three FD001 files "
            f"in {data_path}. Official NASA source: {NASA_DATASET_URL} "
            "(download and extract CMAPSSData.zip)."
        )

    train = _read_engine_file(data_path / "train_FD001.txt")
    test = _read_engine_file(data_path / "test_FD001.txt")
    rul = pd.to_numeric(
        pd.read_csv(data_path / "RUL_FD001.txt", sep=r"\s+", header=None, names=["RUL"])["RUL"],
        errors="coerce",
    )
    if rul.isna().any():
        raise ValueError("RUL_FD001.txt contains a missing or non-numeric RUL value.")
    if len(test["unit_id"].unique()) != len(rul):
        raise ValueError(
            "RUL_FD001.txt must contain one remaining-life value for each engine in test_FD001.txt."
        )
    return train, test, rul.astype(float)


def _read_engine_file(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, sep=r"\s+", header=None, names=RAW_COLUMNS)
    if frame.shape[1] != len(RAW_COLUMNS):
        raise ValueError(f"{path.name} should contain {len(RAW_COLUMNS)} whitespace-separated columns.")
    return frame


def make_demo_data(
    num_engines: int = 36,
    min_cycles: int = 55,
    max_cycles: int = 90,
    seed: int = 17,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Create labelled synthetic sensor patterns for an explicitly selected demo mode."""
    if num_engines < 4 or min_cycles < 2 or max_cycles < min_cycles:
        raise ValueError("Demo data needs at least 4 engines and valid cycle bounds.")

    rng = np.random.default_rng(seed)
    rows: list[list[float]] = []
    test_rul: list[float] = []
    engine_ids = np.arange(1, num_engines + 1)
    train_engine_count = int(num_engines * 0.75)

    for engine_id in engine_ids:
        life = int(rng.integers(min_cycles, max_cycles + 1))
        observed_cycles = life if engine_id <= int(num_engines * 0.75) else int(rng.integers(min_cycles // 2, life))
        remaining_at_last_cycle = life - observed_cycles
        for cycle in range(1, observed_cycles + 1):
            degradation = cycle / life
            operating = [0.1 + rng.normal(0, 0.01), 0.2 + rng.normal(0, 0.01), 100.0]
            sensors = [
                500.0 + rng.normal(0, 0.3),
                640.0 + 28.0 * degradation + rng.normal(0, 1.2),
                1580.0 + 50.0 * degradation + rng.normal(0, 2.0),
                554.0 + 12.0 * degradation + rng.normal(0, 0.8),
                47.0 + 4.0 * degradation + rng.normal(0, 0.3),
                550.0 + 24.0 * degradation + rng.normal(0, 1.0),
                2380.0 + 40.0 * degradation + rng.normal(0, 2.5),
                8070.0 + 120.0 * degradation + rng.normal(0, 5.0),
                8.4 + 0.5 * degradation + rng.normal(0, 0.05),
                1.0 + rng.normal(0, 0.01),
                47.0 + 3.0 * degradation + rng.normal(0, 0.2),
                520.0 + 18.0 * degradation + rng.normal(0, 1.0),
                2380.0 + 35.0 * degradation + rng.normal(0, 2.0),
                8130.0 + 100.0 * degradation + rng.normal(0, 6.0),
                8.4 + 0.4 * degradation + rng.normal(0, 0.04),
                0.03 + rng.normal(0, 0.002),
                390.0 + 16.0 * degradation + rng.normal(0, 1.0),
                2388.0 + 25.0 * degradation + rng.normal(0, 2.0),
                100.0 + rng.normal(0, 0.1),
                39.0 - 2.0 * degradation + rng.normal(0, 0.2),
                23.0 - 1.0 * degradation + rng.normal(0, 0.1),
            ]
            row = [float(engine_id), float(cycle), *operating, *sensors]
            rows.append(row)
        test_rul.append(float(remaining_at_last_cycle))

    train_frame = pd.DataFrame(rows, columns=RAW_COLUMNS)
    train_frame = train_frame[train_frame["unit_id"] <= train_engine_count].reset_index(drop=True)
    test_frame = pd.DataFrame(rows, columns=RAW_COLUMNS)
    test_frame = test_frame[test_frame["unit_id"] > train_engine_count].reset_index(drop=True)
    return train_frame, test_frame, pd.Series(test_rul[train_engine_count:], name="RUL")