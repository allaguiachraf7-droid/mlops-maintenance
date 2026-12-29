"""Compare the runs, best F1 first."""
import os

import mlflow

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
runs = mlflow.search_runs(experiment_names=["predictive-maintenance"],
                          order_by=["metrics.f1 DESC"])
print(runs[["tags.mlflow.runName", "metrics.precision", "metrics.recall",
            "metrics.f1", "metrics.pr_auc"]].to_string(index=False))
