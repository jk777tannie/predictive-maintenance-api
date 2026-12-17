"""Generate synthetic machine data, train a Random Forest and save it.

IMPORTANT: the data is synthetic and the failure label comes from a made-up
rule (see `_failure_probability`). The reported metrics therefore show how well
the model recovers that rule, not how it would perform on real machines.

Run:  python -m app.train
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from app.schemas import FEATURES

MODEL_DIR = Path(__file__).resolve().parent.parent / "model"
MODEL_PATH = MODEL_DIR / "rf_model.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"


def make_data(n: int = 20_000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = rng.uniform(0, 40, n)
    df = pd.DataFrame(
        {
            "operational_hours": np.clip(age * rng.uniform(800, 4000, n), 0, 200_000),
            "temperature_c": rng.normal(60, 15, n).clip(-20, 150),
            "vibration_mms": rng.normal(10, 4, n).clip(-20, 35),
            "sound_db": rng.normal(75, 10, n).clip(20, 125),
            "oil_level_pct": rng.uniform(0, 100, n),
            "coolant_level_pct": rng.uniform(0, 100, n),
            "power_consumption_kw": rng.normal(150, 80, n).clip(-250, 600),
            "last_maintenance_days_ago": rng.uniform(0, 365, n),
            "maintenance_history_count": rng.integers(0, 21, n),
            "failure_history_count": rng.integers(0, 16, n),
            "ai_supervision": rng.integers(0, 2, n),
            "error_codes_last_30_days": rng.integers(0, 16, n),
            "remaining_useful_life_days": rng.uniform(0, 1200, n),
            "machine_age": age,
            "ai_override_events": rng.integers(0, 11, n),
        }
    )
    p = _failure_probability(df)
    df["failure_within_7_days"] = (rng.random(n) < p).astype(int)
    return df


def _failure_probability(df: pd.DataFrame) -> np.ndarray:
    """A made-up rule: hotter, shakier, overdue, error-prone machines fail more."""
    z = (
        -4.3
        + 0.05 * (df["temperature_c"] - 60)
        + 0.12 * (df["vibration_mms"] - 10)
        + 0.006 * (df["last_maintenance_days_ago"] - 180)
        + 0.25 * (df["error_codes_last_30_days"] - 3)
        + 0.15 * df["failure_history_count"]
        - 0.004 * (df["remaining_useful_life_days"] - 600)
        - 0.02 * (df["oil_level_pct"] - 50)
        - 0.8 * df["ai_supervision"]
    )
    return 1 / (1 + np.exp(-z))


def main() -> None:
    df = make_data()
    X, y = df[FEATURES], df["failure_within_7_days"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = RandomForestClassifier(
        n_estimators=200, min_samples_leaf=5, random_state=42, n_jobs=-1
    )
    model.fit(X_train, y_train)
    auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    METRICS_PATH.write_text(
        json.dumps(
            {
                "rows": len(df),
                "failure_rate": round(float(y.mean()), 3),
                "test_auc_on_synthetic_data": round(float(auc), 3),
                "note": "Synthetic data and a made-up labelling rule; not real-world performance.",
            },
            indent=2,
        )
    )
    print(f"Saved {MODEL_PATH}  (synthetic-data test AUC {auc:.3f})")


if __name__ == "__main__":
    main()
