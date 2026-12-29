"""Train the candidate models and log each run in MLflow."""
import os

import mlflow
import mlflow.sklearn

from common import candidates, evaluate, load_data

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
mlflow.set_experiment("predictive-maintenance")
X_train, X_test, y_train, y_test = load_data()

for name, model in candidates().items():
    with mlflow.start_run(run_name=name):
        model.fit(X_train, y_train)
        metrics = evaluate(model, X_test, y_test)
        mlflow.log_param("model_type", name)
        estimator = model[-1] if name == "logistic_regression" else model
        mlflow.log_params(estimator.get_params())
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, name="model",
                                 serialization_format="cloudpickle")
        print(name, {k: round(v, 3) for k, v in metrics.items()})
