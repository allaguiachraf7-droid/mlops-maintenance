"""Register the best run and give it the 'champion' alias."""
import os

import mlflow
from mlflow import MlflowClient

NAME = "maintenance-model"
mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
best = mlflow.search_runs(experiment_names=["predictive-maintenance"],
                          order_by=["metrics.f1 DESC"], max_results=1).iloc[0]
version = mlflow.register_model(f"runs:/{best.run_id}/model", NAME)
MlflowClient().set_registered_model_alias(NAME, "champion", version.version)
print(f"{NAME} v{version.version} is champion ({best['tags.mlflow.runName']})")
