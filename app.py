"""Interactive educational dashboard for engine remaining-life estimates."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st

from dashboard.charts import comparison_chart, sensor_history_chart
from dashboard.components import health_status, maintenance_action
from src.data_loader import DEFAULT_DATA_DIR
from src.data_loader import PROJECT_ROOT, load_dataset, make_demo_data
from src.feature_engineering import build_features
from src.predict import predict_rul
from src.train_model import evaluate_test_engines, train_models

MODEL_FILE = PROJECT_ROOT / "models" / "best_model.joblib"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

st.set_page_config(page_title="Predictive Maintenance Dashboard", page_icon="⚙", layout="wide")
st.markdown(
    """
    <style>
    :root { --ink: #203437; --muted: #647779; --line: #dce5e2; --mint: #e7f2eb; --signal: #cf7047; }
    .stApp { background: linear-gradient(135deg, #f8faf8 0%, #edf3ef 100%); color: var(--ink); }
    [data-testid="stSidebar"] { background: #eaf0ec; border-right: 1px solid var(--line); }
    h1, h2, h3 { color: #203437; letter-spacing: 0; }
    .dashboard-kicker { color: #a64e31; font-size: 0.78rem; font-weight: 700; letter-spacing: 0.12em; }
    .dashboard-subtitle { color: var(--muted); font-size: 1.03rem; margin-top: -0.5rem; }
    div[data-testid="stMetric"] { background: rgba(255,255,255,0.82); border: 1px solid var(--line); padding: 14px 16px; border-radius: 6px; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Creating the clearly labelled synthetic demo model...")
def get_demo_runtime() -> dict[str, Any]:
    train_frame, test_frame, test_rul = make_demo_data(num_engines=48)
    bundle, comparison = train_models(train_frame)
    test_metrics = evaluate_test_engines(bundle, test_frame, test_rul)
    evaluations = comparison.assign(split="engine-level validation")
    test_row = {"model": bundle["model_name"], "split": "synthetic demo test engines", **test_metrics}
    evaluations = pd.concat([evaluations, pd.DataFrame([test_row])], ignore_index=True)
    return {
        "fleet": test_frame,
        "model": bundle,
        "comparison": comparison,
        "evaluations": evaluations,
        "source": "Synthetic demo data (not NASA C-MAPSS)",
    }


@st.cache_data(show_spinner=False)
def get_nasa_data(data_dir: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    return load_dataset(data_dir)


@st.cache_resource(show_spinner=False)
def get_saved_model(path: str, modified_time: float) -> dict[str, Any]:
    del modified_time
    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or "model" not in bundle or "feature_columns" not in bundle:
        raise ValueError("The saved model file is not a compatible project model. Train it again.")
    return bundle


def build_fleet_predictions(fleet: pd.DataFrame, bundle: dict[str, Any]) -> pd.DataFrame:
    features = build_features(fleet)
    final_positions = features.groupby("unit_id", sort=True).tail(1).index
    latest = features.loc[final_positions]
    model_inputs = latest[bundle["feature_columns"]]
    predicted = bundle["model"].predict(model_inputs)
    return pd.DataFrame({"Engine ID": latest["unit_id"].astype(int).to_numpy(), "Predicted RUL": predicted}).assign(
        **{"Predicted RUL": lambda frame: frame["Predicted RUL"].clip(lower=0)}
    )


def add_health_columns(frame: pd.DataFrame, healthy_threshold: float, critical_threshold: float) -> pd.DataFrame:
    result = frame.copy()
    result["Health status"] = result["Predicted RUL"].map(
        lambda value: health_status(float(value), healthy_threshold, critical_threshold)
    )
    result["Suggested action"] = result["Health status"].map(maintenance_action)
    return result


def render_header() -> None:
    st.markdown('<div class="dashboard-kicker">ENGINE HEALTH / FD001</div>', unsafe_allow_html=True)
    st.title("PREDICTIVE MAINTENANCE DASHBOARD")
    st.markdown('<div class="dashboard-subtitle">AI-Powered Aircraft Engine Health Monitoring System</div>', unsafe_allow_html=True)
    st.caption("Educational simulation only. This dashboard is not a certified aircraft safety or maintenance system.")


def render_engine_view(fleet: pd.DataFrame, bundle: dict[str, Any], sensor: str | None = None) -> None:
    engine_ids = sorted(fleet["unit_id"].astype(int).unique().tolist())
    selected_id = int(st.selectbox("Select engine ID", engine_ids, key="engine_selector"))
    history = fleet[fleet["unit_id"].astype(int) == selected_id].sort_values("time_cycles")
    first_cycle = int(history["time_cycles"].min())
    last_cycle = int(history["time_cycles"].max())
    selected_cycle = st.slider(
        "Engine cycle",
        min_value=first_cycle,
        max_value=last_cycle,
        value=last_cycle,
        key="cycle_selector",
    )
    predicted_rul = predict_rul(bundle, history, selected_cycle)
    st.subheader(f"Engine {selected_id:03d}")
    left, middle, right = st.columns(3)
    left.metric("Selected cycle", f"{selected_cycle:,}")
    middle.metric("Predicted remaining life", f"{predicted_rul:.1f} cycles")
    middle_status = health_status(predicted_rul, st.session_state.healthy_threshold, st.session_state.critical_threshold)
    right.metric("Health status", middle_status)
    st.info(
        "The model estimates remaining cycles from this engine's readings up to the selected cycle. "
        "It is a statistical estimate, not a component diagnosis or maintenance clearance."
    )

    if sensor is None:
        sensor = st.selectbox("Sensor to inspect", [column for column in fleet if column.startswith("sensor_")], key="sensor_selector")
    st.plotly_chart(sensor_history_chart(history, sensor, selected_cycle), use_container_width=True)
    st.caption(f"Showing readings through cycle {selected_cycle}.")


def main() -> None:
    st.sidebar.title("Navigation")
    demo_mode = st.sidebar.checkbox("Use synthetic demo data", value=False, help="Clearly labelled generated data. It is not the NASA dataset.")
    page = st.sidebar.radio(
        "Dashboard section",
        ["Home Dashboard", "Engine Selection", "Sensor Monitoring", "Maintenance Alerts", "Engine Comparison", "Model Performance", "Maintenance Insights"],
    )
    st.sidebar.divider()
    st.sidebar.subheader("Alert thresholds")
    st.session_state.healthy_threshold = st.sidebar.slider("Healthy above (cycles)", 10, 125, 50)
    st.session_state.critical_threshold = st.sidebar.slider("Critical below (cycles)", 0, 100, 20)
    if st.session_state.critical_threshold >= st.session_state.healthy_threshold:
        st.sidebar.error("Critical threshold must be lower than the healthy threshold.")
        st.stop()

    try:
        if demo_mode:
            runtime = get_demo_runtime()
        else:
            train_data, test_data, test_rul = get_nasa_data(str(DEFAULT_DATA_DIR))
            if not MODEL_FILE.is_file():
                st.error("The trained model is missing. Run `python -m src.train_model` from the project folder first.")
                st.info("If the NASA files are unavailable, enable **Use synthetic demo data** in the sidebar.")
                st.stop()
            model = get_saved_model(str(MODEL_FILE), MODEL_FILE.stat().st_mtime)
            comparison_path = OUTPUT_DIR / "model_comparison.csv"
            evaluation_path = OUTPUT_DIR / "evaluation_results.csv"
            comparison = pd.read_csv(comparison_path) if comparison_path.is_file() else pd.DataFrame()
            evaluations = pd.read_csv(evaluation_path) if evaluation_path.is_file() else pd.DataFrame()
            runtime = {
                "fleet": test_data,
                "model": model,
                "comparison": comparison,
                "evaluations": evaluations,
                "source": "NASA C-MAPSS FD001 test engines",
            }
            del train_data, test_rul
    except Exception as error:
        st.title("PREDICTIVE MAINTENANCE DASHBOARD")
        st.error(f"Dashboard data could not be loaded: {error}")
        st.markdown(
            "Download the NASA FD001 files with `python scripts/download_dataset.py`, then train the models with "
            "`python -m src.train_model`. The optional synthetic mode can be used without NASA files."
        )
        st.stop()

    fleet = runtime["fleet"]
    bundle = runtime["model"]
    comparison = runtime["comparison"]
    evaluations = runtime["evaluations"]
    predictions = build_fleet_predictions(fleet, bundle)
    predictions = add_health_columns(
        predictions, st.session_state.healthy_threshold, st.session_state.critical_threshold
    )

    render_header()
    st.caption(f"Data source: {runtime['source']}  |  Selected model: {bundle.get('model_name', 'Loaded model')}")

    if page == "Home Dashboard":
        counts = predictions["Health status"].value_counts()
        healthy, warning, critical, average_rul, total = st.columns(5)
        healthy.metric("Healthy engines", int(counts.get("Healthy", 0)))
        warning.metric("Warning engines", int(counts.get("Warning", 0)))
        critical.metric("Critical engines", int(counts.get("Critical", 0)))
        average_rul.metric("Average predicted RUL", f"{predictions['Predicted RUL'].mean():.1f} cycles")
        total.metric("Engines monitored", len(predictions))
        st.subheader("Fleet health summary")
        st.plotly_chart(comparison_chart(predictions), use_container_width=True)
        st.dataframe(predictions.sort_values("Predicted RUL").head(8), use_container_width=True, hide_index=True)

    elif page == "Engine Selection":
        render_engine_view(fleet, bundle)

    elif page == "Sensor Monitoring":
        sensor_columns = [column for column in fleet if column.startswith("sensor_")]
        sensor_groups = {
            "Temperature / pressure examples": ["sensor_2", "sensor_3", "sensor_4", "sensor_7", "sensor_11", "sensor_12"],
            "Fan / compressor examples": ["sensor_8", "sensor_9", "sensor_13", "sensor_14", "sensor_15", "sensor_17", "sensor_20", "sensor_21"],
            "All available sensors": sensor_columns,
        }
        choice = st.selectbox("Sensor group", list(sensor_groups), key="sensor_group")
        available = [sensor for sensor in sensor_groups[choice] if sensor in sensor_columns]
        selected_sensor = st.selectbox("Sensor reading", available, key="sensor_group_choice")
        render_engine_view(fleet, bundle, selected_sensor)

    elif page == "Maintenance Alerts":
        alert_rows = predictions[predictions["Health status"] != "Healthy"].sort_values("Predicted RUL")
        st.subheader("Maintenance alert queue")
        if alert_rows.empty:
            st.success("No engines are currently inside the configured warning or critical bands.")
        else:
            st.dataframe(alert_rows, use_container_width=True, hide_index=True)
        st.caption("Thresholds are configurable teaching examples, not approved maintenance limits.")

    elif page == "Engine Comparison":
        options = predictions["Engine ID"].tolist()
        chosen = st.multiselect("Choose engines to compare", options, default=options[: min(6, len(options))])
        selected = predictions[predictions["Engine ID"].isin(chosen)].sort_values("Predicted RUL")
        if selected.empty:
            st.info("Choose one or more engines to see a comparison.")
        else:
            st.plotly_chart(comparison_chart(selected), use_container_width=True)
            st.dataframe(selected, use_container_width=True, hide_index=True)

    elif page == "Model Performance":
        st.subheader("Validation model comparison")
        st.caption("Models are ranked using terminal-cycle predictions on held-out engine IDs.")
        if comparison.empty:
            st.info("Model comparison results are unavailable. Train the models to generate them.")
        else:
            st.dataframe(comparison, use_container_width=True, hide_index=True)
            best_name = bundle.get("model_name", "Not available")
            st.success(f"Best validation model selected: {best_name}")
        st.subheader("Evaluation results")
        if evaluations.empty:
            st.info("Evaluation results are not available yet.")
        else:
            st.dataframe(evaluations, use_container_width=True, hide_index=True)
        st.caption("MAE and RMSE are measured in cycles. R² is a goodness-of-fit score; higher is generally better.")

    elif page == "Maintenance Insights":
        st.subheader("Engine-level observations")
        selected_id = int(st.selectbox("Engine to inspect", predictions["Engine ID"].tolist(), key="insight_engine"))
        engine = predictions[predictions["Engine ID"] == selected_id].iloc[0]
        history = fleet[fleet["unit_id"].astype(int) == selected_id].sort_values("time_cycles")
        st.metric("Predicted remaining life", f"{engine['Predicted RUL']:.1f} cycles", engine["Health status"])
        window = min(10, max(2, len(history) // 3))
        sensor_columns = [column for column in history if column.startswith("sensor_")]
        changes = []
        if len(history) >= window * 2:
            for sensor_name in sensor_columns:
                older = history[sensor_name].iloc[-2 * window : -window].mean()
                recent = history[sensor_name].iloc[-window:].mean()
                changes.append((sensor_name, float(recent - older)))
        if changes:
            changes.sort(key=lambda item: abs(item[1]), reverse=True)
            st.write("Largest recent reading changes (latest window versus the previous window):")
            st.dataframe(
                pd.DataFrame(changes[:5], columns=["Sensor", "Mean reading change"]),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("There are not enough cycles to summarize recent sensor changes.")
        st.warning("A sensor trend is an observation only. It does not prove a component failure or identify its cause.")
        st.write(maintenance_action(str(engine["Health status"])))


if __name__ == "__main__":
    main()