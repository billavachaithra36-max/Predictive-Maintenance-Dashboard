"""Plotly charts used by the Streamlit dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

STATUS_COLORS = {"Healthy": "#2d8a69", "Warning": "#d89a2b", "Critical": "#c74a4a"}


def sensor_history_chart(history: pd.DataFrame, sensor: str, selected_cycle: int) -> go.Figure:
    figure = px.line(history, x="time_cycles", y=sensor, markers=True, template="plotly_white")
    figure.add_vline(x=selected_cycle, line_dash="dash", line_color="#c74a4a")
    figure.update_layout(
        title=f"{sensor.replace('_', ' ').title()} over engine cycles",
        xaxis_title="Engine cycle",
        yaxis_title="Sensor reading",
        margin={"l": 20, "r": 20, "t": 55, "b": 20},
        hovermode="x unified",
    )
    return figure


def comparison_chart(frame: pd.DataFrame) -> go.Figure:
    ordered = frame.sort_values("Predicted RUL", ascending=True)
    figure = px.bar(
        ordered,
        x="Predicted RUL",
        y="Engine ID",
        color="Health status",
        color_discrete_map=STATUS_COLORS,
        orientation="h",
        template="plotly_white",
        text_auto=".1f",
    )
    figure.update_layout(
        xaxis_title="Predicted remaining cycles",
        yaxis_title="Engine",
        legend_title="Health status",
        margin={"l": 20, "r": 20, "t": 20, "b": 20},
    )
    return figure