from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

DEFAULT_DATA_PATH = Path("data/PJMW_hourly.csv")
DEFAULT_MODEL_PATH = Path("models/pjmw_hourly_model.joblib")


def load_data(data_path: Path | str = DEFAULT_DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(data_path)
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df = df.rename(columns={"PJMW_MW": "load_mw"})
    df = df[["Datetime", "load_mw"]].dropna().sort_values("Datetime")
    return df.reset_index(drop=True)


def _time_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    hour = index.hour
    dayofweek = index.dayofweek
    month = index.month
    dayofyear = index.dayofyear

    features = pd.DataFrame(
        {
            "hour": hour,
            "dayofweek": dayofweek,
            "month": month,
            "dayofyear": dayofyear,
            "is_weekend": (dayofweek >= 5).astype(int),
            "hour_sin": np.sin(2 * np.pi * hour / 24),
            "hour_cos": np.cos(2 * np.pi * hour / 24),
            "dow_sin": np.sin(2 * np.pi * dayofweek / 7),
            "dow_cos": np.cos(2 * np.pi * dayofweek / 7),
        },
        index=index,
    )
    return features


def build_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, list[str]]:
    indexed = df.set_index("Datetime")

    features = _time_features(indexed.index)
    features["lag_1"] = indexed["load_mw"].shift(1)
    features["lag_24"] = indexed["load_mw"].shift(24)
    features["lag_168"] = indexed["load_mw"].shift(168)
    features["roll_mean_24"] = indexed["load_mw"].shift(1).rolling(24).mean()
    features["roll_mean_168"] = indexed["load_mw"].shift(1).rolling(168).mean()

    combined = features.copy()
    combined["target"] = indexed["load_mw"]
    combined = combined.dropna()

    y = combined.pop("target")
    feature_cols = combined.columns.tolist()
    return combined, y, feature_cols


def train_model(df: pd.DataFrame) -> Tuple[HistGradientBoostingRegressor, Dict[str, float], list[str]]:
    x, y, feature_cols = build_features(df)

    split_idx = int(len(x) * 0.8)
    x_train, x_test = x.iloc[:split_idx], x.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    model = HistGradientBoostingRegressor(
        loss="squared_error",
        learning_rate=0.05,
        max_depth=8,
        max_iter=400,
        l2_regularization=0.1,
        random_state=42,
    )
    model.fit(x_train, y_train)

    preds = model.predict(x_test)
    mae = mean_absolute_error(y_test, preds)
    rmse = mean_squared_error(y_test, preds) ** 0.5
    safe_denominator = np.where(np.abs(y_test.values) < 1e-6, 1, y_test.values)
    mape = float(np.mean(np.abs((y_test.values - preds) / safe_denominator)) * 100)

    metrics = {
        "mae": float(mae),
        "rmse": float(rmse),
        "mape_percent": float(mape),
        "train_rows": float(len(x_train)),
        "test_rows": float(len(x_test)),
    }
    return model, metrics, feature_cols


def train_and_save(
    data_path: Path | str = DEFAULT_DATA_PATH,
    model_path: Path | str = DEFAULT_MODEL_PATH,
) -> Dict[str, float]:
    data_path = Path(data_path)
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    df = load_data(data_path)
    model, metrics, feature_cols = train_model(df)

    artifact = {
        "model": model,
        "feature_cols": feature_cols,
        "history": df,
        "metrics": metrics,
    }
    joblib.dump(artifact, model_path)
    return metrics


if __name__ == "__main__":
    output = train_and_save()
    print("Training done:")
    for key, value in output.items():
        print(f"{key}: {value:.4f}")
