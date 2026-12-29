"""FastAPI service: /health and /predict."""
from pathlib import Path
from typing import Literal

import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

model = mlflow.sklearn.load_model(str(Path(__file__).parent / "model"))
app = FastAPI(title="Predictive maintenance API")


class Machine(BaseModel):
    type: Literal["L", "M", "H"]
    air_temperature: float = Field(ge=250, le=350, description="Kelvin")
    process_temperature: float = Field(ge=250, le=370, description="Kelvin")
    rotational_speed: float = Field(gt=0, le=5000, description="rpm")
    torque: float = Field(ge=0, le=150, description="Nm")
    tool_wear: float = Field(ge=0, le=500, description="minutes")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(machine: Machine):
    row = machine.model_dump()
    row["type"] = {"L": 0, "M": 1, "H": 2}[row["type"]]
    X = pd.DataFrame([row]).astype(float)
    probability = float(model.predict_proba(X)[0, 1])
    return {"failure": probability >= 0.5,
            "probability": round(probability, 4)}
