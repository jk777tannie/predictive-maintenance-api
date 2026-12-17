import pytest
from fastapi.testclient import TestClient

from app import main, train
from app.main import app, risk_band

client = TestClient(app)

EXAMPLE = {
    "operational_hours": 50000,
    "temperature_c": 60,
    "vibration_mms": 10,
    "sound_db": 75,
    "oil_level_pct": 70,
    "coolant_level_pct": 65,
    "power_consumption_kw": 150,
    "last_maintenance_days_ago": 90,
    "maintenance_history_count": 4,
    "failure_history_count": 2,
    "ai_supervision": 0,
    "error_codes_last_30_days": 3,
    "remaining_useful_life_days": 200,
    "machine_age": 25,
    "ai_override_events": 0,
}


@pytest.fixture(scope="session", autouse=True)
def trained_model():
    if not train.MODEL_PATH.exists():
        train.main()
    main._model = None


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_returns_valid_probability():
    r = client.post("/predict", json=EXAMPLE)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["failure_probability"] <= 1
    assert body["risk_level"] in {"low", "moderate", "high"}


def test_risky_machine_scores_higher_than_healthy_one():
    risky = {**EXAMPLE, "temperature_c": 110, "vibration_mms": 25,
             "last_maintenance_days_ago": 360, "error_codes_last_30_days": 12,
             "failure_history_count": 10, "remaining_useful_life_days": 10}
    healthy = {**EXAMPLE, "temperature_c": 45, "vibration_mms": 5,
               "last_maintenance_days_ago": 10, "error_codes_last_30_days": 0,
               "failure_history_count": 0, "remaining_useful_life_days": 1000,
               "ai_supervision": 1}
    p_risky = client.post("/predict", json=risky).json()["failure_probability"]
    p_healthy = client.post("/predict", json=healthy).json()["failure_probability"]
    assert p_risky > p_healthy


def test_out_of_range_input_is_rejected():
    r = client.post("/predict", json={**EXAMPLE, "oil_level_pct": 150})
    assert r.status_code == 422


def test_missing_field_is_rejected():
    bad = {k: v for k, v in EXAMPLE.items() if k != "temperature_c"}
    assert client.post("/predict", json=bad).status_code == 422


@pytest.mark.parametrize(
    "p,level", [(0.0, "low"), (0.29, "low"), (0.30, "moderate"),
                (0.59, "moderate"), (0.60, "high"), (1.0, "high")]
)
def test_risk_band_boundaries(p, level):
    assert risk_band(p)[0] == level
