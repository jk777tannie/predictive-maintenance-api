"""FastAPI service that returns a machine failure risk for one set of readings."""
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from app.schemas import FEATURES, MachineReading, Prediction
from app.train import MODEL_PATH

app = FastAPI(
    title="Predictive Maintenance API",
    description="Failure-risk prediction for one machine. Demo model trained on synthetic data.",
    version="0.1.0",
)

_model = None


def get_model():
    """Load the model on first use so the app can start before training."""
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise HTTPException(
                status_code=503,
                detail="Model not trained yet. Run: python -m app.train",
            )
        _model = joblib.load(MODEL_PATH)
    return _model


def risk_band(probability: float) -> tuple[str, str]:
    """Same bands as the R-Shiny app: >=60% high, >=30% moderate, else low."""
    pct = probability * 100
    if pct >= 60:
        return "high", "Immediate maintenance inspection recommended."
    if pct >= 30:
        return "moderate", "Schedule maintenance within 3-5 days."
    return "low", "Machine operating within normal parameters."


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_trained": MODEL_PATH.exists()}


@app.post("/predict", response_model=Prediction)
def predict(reading: MachineReading) -> Prediction:
    model = get_model()
    row = pd.DataFrame([reading.model_dump()])[FEATURES]
    probability = float(model.predict_proba(row)[0, 1])
    level, recommendation = risk_band(probability)
    return Prediction(
        failure_probability=round(probability, 4),
        risk_level=level,
        recommendation=recommendation,
    )
