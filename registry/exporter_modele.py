"""Export the champion model to api/model so the API can run without MLflow."""
import os
import shutil
from pathlib import Path

import mlflow
import mlflow.sklearn

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
target = Path(__file__).resolve().parents[1] / "api" / "model"
shutil.rmtree(target, ignore_errors=True)
model = mlflow.sklearn.load_model("models:/maintenance-model@champion")
mlflow.sklearn.save_model(model, target, serialization_format="cloudpickle")
print("exported to", target)
