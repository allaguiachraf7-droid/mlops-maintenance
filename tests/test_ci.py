"""Quality gate: the exported model must stay good enough."""
import mlflow.sklearn

from training.common import evaluate, load_data


def test_model_quality():
    _, X_test, _, y_test = load_data()
    metrics = evaluate(mlflow.sklearn.load_model("api/model"), X_test, y_test)
    assert metrics["f1"] >= 0.5
    assert metrics["recall"] >= 0.6
