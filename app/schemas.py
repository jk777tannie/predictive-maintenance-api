"""Request and response models for the prediction API.

The 15 input fields and their allowed ranges mirror the input form of the
R-Shiny predictive maintenance app (jk777tannie/R-Shiny-App).
"""
from typing import Literal

from pydantic import BaseModel, Field

FEATURES = [
    "operational_hours",
    "temperature_c",
    "vibration_mms",
    "sound_db",
    "oil_level_pct",
    "coolant_level_pct",
    "power_consumption_kw",
    "last_maintenance_days_ago",
    "maintenance_history_count",
    "failure_history_count",
    "ai_supervision",
    "error_codes_last_30_days",
    "remaining_useful_life_days",
    "machine_age",
    "ai_override_events",
]


class MachineReading(BaseModel):
    operational_hours: float = Field(ge=0, le=200_000)
    temperature_c: float = Field(ge=-20, le=150)
    vibration_mms: float = Field(ge=-20, le=35)
    sound_db: float = Field(ge=20, le=125)
    oil_level_pct: float = Field(ge=0, le=100)
    coolant_level_pct: float = Field(ge=0, le=100)
    power_consumption_kw: float = Field(ge=-250, le=600)
    last_maintenance_days_ago: float = Field(ge=0, le=365)
    maintenance_history_count: int = Field(ge=0, le=20)
    failure_history_count: int = Field(ge=0, le=15)
    ai_supervision: Literal[0, 1]
    error_codes_last_30_days: int = Field(ge=0, le=15)
    remaining_useful_life_days: float = Field(ge=0, le=1200)
    machine_age: float = Field(ge=0, le=40)
    ai_override_events: int = Field(ge=0, le=10)

    model_config = {
        "json_schema_extra": {
            "example": {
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
        }
    }


class Prediction(BaseModel):
    failure_probability: float = Field(ge=0, le=1)
    risk_level: Literal["low", "moderate", "high"]
    recommendation: str
