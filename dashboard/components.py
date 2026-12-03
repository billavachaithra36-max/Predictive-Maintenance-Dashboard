"""Small presentation helpers for statuses and maintenance suggestions."""

from __future__ import annotations


def health_status(rul: float, healthy_threshold: float, critical_threshold: float) -> str:
    if rul < critical_threshold:
        return "Critical"
    if rul <= healthy_threshold:
        return "Warning"
    return "Healthy"


def maintenance_action(status: str) -> str:
    actions = {
        "Healthy": "Continue routine monitoring and scheduled inspections.",
        "Warning": "Review the engine record and plan a maintenance assessment.",
        "Critical": "Prioritize an expert review before the next planned operation.",
    }
    return actions.get(status, "Review the prediction and consult qualified maintenance staff.")