from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd


def load_artifact(model_path: Path | str):
    return joblib.load(model_path)


def _build_feature_row(ts: pd.Timestamp, history_values: list[float]) -> dict:
    hour = ts.hour
    dayofweek = ts.dayofweek
    month = ts.month
    dayofyear = ts.dayofyear

    return {
        "hour": hour,
        "dayofweek": dayofweek,
        "month": month,
        "dayofyear": dayofyear,
        "is_weekend": int(dayofweek >= 5),
        "hour_sin": float(np.sin(2 * np.pi * hour / 24)),
        "hour_cos": float(np.cos(2 * np.pi * hour / 24)),
        "dow_sin": float(np.sin(2 * np.pi * dayofweek / 7)),
        "dow_cos": float(np.cos(2 * np.pi * dayofweek / 7)),
        "lag_1": float(history_values[-1]),
        "lag_24": float(history_values[-24]),
        "lag_168": float(history_values[-168]),
        "roll_mean_24": float(np.mean(history_values[-24:])),
        "roll_mean_168": float(np.mean(history_values[-168:])),
    }


def forecast_hourly(
    artifact: dict,
    start_time: pd.Timestamp,
    hours: int,
    history_values: list[float],
) -> pd.DataFrame:
    if len(history_values) < 168:
        raise ValueError("Cần ít nhất 168 điểm lịch sử để dự báo.")
    if hours <= 0:
        raise ValueError("Số giờ dự báo phải lớn hơn 0.")

    model = artifact["model"]
    feature_cols = artifact["feature_cols"]

    current_history = history_values.copy()
    future_times = pd.date_range(start=start_time, periods=hours, freq="h")

    preds = []
    for ts in future_times:
        row = _build_feature_row(ts, current_history)
        frame = pd.DataFrame([row])[feature_cols]
        pred = float(model.predict(frame)[0])
        preds.append(pred)
        current_history.append(pred)

    return pd.DataFrame({"Datetime": future_times, "Forecast_MW": preds})
