"""Train, compare, evaluate, and save the FD001 RUL regression models."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data_loader import DEFAULT_DATA_DIR, PROJECT_ROOT, load_dataset, make_demo_data
from src.evaluation import regression_metrics
from src.feature_engineering import build_features, feature_columns
from src.preprocessing import add_rul_labels

MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"
OUTPUT_DIR = PROJECT_ROOT / "outputs"


def _candidate_models() -> dict[str, Any]:
    return {
        "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Random Forest": RandomForestRegressor(
            n_estimators=120, min_samples_leaf=2, n_jobs=-1, random_state=42
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=100, learning_rate=0.05, max_depth=2, random_state=42
        ),
    }


def validation_snapshot_indices(
    validation_features: pd.DataFrame, life_fractions: tuple[float, ...] = (0.5, 0.7, 0.9)
) -> list[int]:
    """Choose repeatable mid- and late-life rows, with equal snapshots per engine."""
    positions: list[int] = []
    for _, engine_rows in validation_features.groupby("unit_id", sort=False):
        final_cycle = float(engine_rows["time_cycles"].max())
        selected: set[int] = set()
        for fraction in life_fractions:
            if not 0.0 < fraction <= 1.0:
                raise ValueError("life_fractions must be greater than 0 and no greater than 1.")
            closest = (engine_rows["time_cycles"] - final_cycle * fraction).abs().idxmin()
            selected.add(int(closest))
        positions.extend(sorted(selected))
    return positions


def train_models(train_frame: pd.DataFrame, validation_size: float = 0.2) -> tuple[dict[str, Any], pd.DataFrame]:
    """Choose a model using in-life snapshots from held-out engine IDs."""
    if not 0.05 <= validation_size <= 0.5:
        raise ValueError("validation_size must be between 0.05 and 0.5.")
    labelled = add_rul_labels(train_frame).sort_values(["unit_id", "time_cycles"]).reset_index(drop=True)
    features = build_features(labelled)
    columns = feature_columns(features)
    target = labelled["RUL"].reset_index(drop=True)
    engine_ids = features["unit_id"].reset_index(drop=True)
    unique_engines = engine_ids.nunique()
    if unique_engines < 4:
        raise ValueError("At least 4 distinct engines are needed for an engine-level validation split.")

    split = GroupShuffleSplit(n_splits=1, test_size=validation_size, random_state=42)
    train_indices, validation_indices = next(split.split(features[columns], target, groups=engine_ids))
    train_X = features.iloc[train_indices][columns]
    train_y = target.iloc[train_indices]
    validation_features = features.iloc[validation_indices].copy()
    validation_positions = validation_snapshot_indices(validation_features)
    validation_X = features.loc[validation_positions, columns]
    validation_y = target.loc[validation_positions]

    comparison_rows: list[dict[str, float | str]] = []
    for model_name, model in _candidate_models().items():
        model.fit(train_X, train_y)
        scores = regression_metrics(validation_y, model.predict(validation_X))
        comparison_rows.append({"model": model_name, **scores})

    comparison = pd.DataFrame(comparison_rows).sort_values(["MAE", "RMSE"]).reset_index(drop=True)
    best_name = str(comparison.iloc[0]["model"])
    best_model = _candidate_models()[best_name]
    best_model.fit(features[columns], target)
    bundle = {
        "model": best_model,
        "model_name": best_name,
        "feature_columns": columns,
        "validation_metrics": comparison.set_index("model").to_dict(orient="index"),
        "validation_engine_count": int(validation_features["unit_id"].nunique()),
        "training_engine_count": int(unique_engines),
    }
    return bundle, comparison


def evaluate_test_engines(
    bundle: dict[str, Any], test_frame: pd.DataFrame, test_rul: pd.Series
) -> dict[str, float]:
    """Score test labels at each engine's last observed cycle."""
    features = build_features(test_frame)
    final_positions = features.groupby("unit_id", sort=True).tail(1).index
    final_features = features.loc[final_positions]
    ids = final_features["unit_id"].astype(int).tolist()
    if len(ids) != len(test_rul):
        raise ValueError("Test engine count does not match the number of RUL labels.")
    expected = pd.Series(test_rul.to_numpy(dtype=float), index=sorted(features["unit_id"].unique()))
    actual = expected.loc[ids]
    predicted = bundle["model"].predict(final_features[bundle["feature_columns"]])
    return regression_metrics(actual, predicted)


def run_training(
    data_dir: Path | str = DEFAULT_DATA_DIR,
    model_path: Path | str | None = None,
    output_dir: Path | str | None = None,
    demo_data: bool = False,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Train and write the model artifact and honest validation/test score files."""
    if demo_data:
        train_frame, test_frame, test_rul = make_demo_data()
    else:
        train_frame, test_frame, test_rul = load_dataset(data_dir)

    bundle, comparison = train_models(train_frame)
    evaluation_rows: list[dict[str, float | str]] = [
        {"model": row["model"], "split": "engine-level validation", "MAE": row["MAE"], "RMSE": row["RMSE"], "R2": row["R2"]}
        for row in comparison.to_dict(orient="records")
    ]
    test_metrics = evaluate_test_engines(bundle, test_frame, test_rul)
    evaluation_rows.append(
        {"model": bundle["model_name"], "split": "FD001 test engines", **test_metrics}
    )
    evaluations = pd.DataFrame(evaluation_rows)

    default_model_path = PROJECT_ROOT / "models" / "demo_model.joblib" if demo_data else MODEL_PATH
    default_output_dir = OUTPUT_DIR / "demo" if demo_data else OUTPUT_DIR
    model_file = Path(model_path) if model_path is not None else default_model_path
    results_dir = Path(output_dir) if output_dir is not None else default_output_dir
    model_file.parent.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_file)
    comparison.to_csv(results_dir / "model_comparison.csv", index=False)
    evaluations.to_csv(results_dir / "evaluation_results.csv", index=False)
    return bundle, comparison, evaluations


def main() -> None:
    parser = argparse.ArgumentParser(description="Train FD001 predictive maintenance models.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Folder containing the three NASA FD001 files.")
    parser.add_argument("--demo-data", action="store_true", help="Use explicitly synthetic demo data instead of NASA data.")
    args = parser.parse_args()
    bundle, comparison, evaluations = run_training(data_dir=args.data_dir, demo_data=args.demo_data)
    print(f"Selected model: {bundle['model_name']}")
    print("\nValidation comparison:")
    print(comparison.to_string(index=False))
    print("\nEvaluation results:")
    print(evaluations.to_string(index=False))
    saved_path = PROJECT_ROOT / "models" / "demo_model.joblib" if args.demo_data else MODEL_PATH
    print(f"\nSaved model to: {saved_path}")


if __name__ == "__main__":
    main()