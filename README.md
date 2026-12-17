# Predictive Maintenance API

A small REST API that returns the failure risk of a machine from 15 sensor and maintenance readings.

It is a Python re-implementation of the prediction part of my R-Shiny predictive maintenance app
([jk777tannie/R-Shiny-App](https://github.com/jk777tannie/R-Shiny-App)). It uses the same 15 inputs and
the same risk bands (>= 60% high, >= 30% moderate, otherwise low).

## Important: what the model is and is not

- The model is a Random Forest trained on **synthetic data generated in `app/train.py`**.
- The failure label comes from a **made-up rule**, so the reported test AUC (about 0.88) shows how well the
  model recovers that rule. It is **not** real-world performance and is **not** the model from the R project.
- To use real data, replace `make_data()` in `app/train.py` with your own loader.

## Run it

```bash
pip install -r requirements.txt
python -m app.train            # trains the model and writes model/rf_model.joblib
uvicorn app.main:app --reload  # serves on http://127.0.0.1:8000
```

Interactive docs are at `http://127.0.0.1:8000/docs`.

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
  "operational_hours": 50000, "temperature_c": 60, "vibration_mms": 10, "sound_db": 75,
  "oil_level_pct": 70, "coolant_level_pct": 65, "power_consumption_kw": 150,
  "last_maintenance_days_ago": 90, "maintenance_history_count": 4, "failure_history_count": 2,
  "ai_supervision": 0, "error_codes_last_30_days": 3, "remaining_useful_life_days": 200,
  "machine_age": 25, "ai_override_events": 0 }'
```

Response shape:

```json
{"failure_probability": 0.0, "risk_level": "low", "recommendation": "..."}
```

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Service status and whether a model is trained |
| POST | `/predict` | Failure probability, risk level and recommendation for one machine |

Inputs are validated: out-of-range or missing fields return HTTP 422.

## Tests

```bash
pytest -q
```

Covers the health check, a valid prediction, validation errors, risk-band boundaries and a check that a risky
machine scores higher than a healthy one. The same tests run in GitHub Actions on every push.

## Docker

```bash
docker build -t predictive-maintenance-api .
docker run -p 8000:8000 predictive-maintenance-api
```

## Project layout

```
app/schemas.py   input and output models with validation
app/train.py     synthetic data, training, saving the model
app/main.py      FastAPI app and risk bands
tests/           pytest suite
```
