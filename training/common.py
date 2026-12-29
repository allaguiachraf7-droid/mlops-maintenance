"""Data preparation shared by all training scripts."""
from pathlib import Path

import pandas as pd
from sklearn.ensemble import (HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = Path(__file__).resolve().parents[1] / "data" / "ai4i2020.csv"
RENAME = {
    "Type": "type",
    "Air temperature [K]": "air_temperature",
    "Process temperature [K]": "process_temperature",
    "Rotational speed [rpm]": "rotational_speed",
    "Torque [Nm]": "torque",
    "Tool wear [min]": "tool_wear",
}
TARGET = "Machine failure"


def load_data():
    df = pd.read_csv(DATA).rename(columns=RENAME)
    # Only sensor columns are kept: TWF, HDF, PWF, OSF and RNF describe the
    # failure itself (data leakage), UDI and Product ID are identifiers.
    X = df[list(RENAME.values())].copy()
    X["type"] = X["type"].map({"L": 0, "M": 1, "H": 2})
    X = X.astype(float)
    y = df[TARGET]
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)


def candidates():
    return {
        "logistic_regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=1000)),
        "random_forest": RandomForestClassifier(
            n_estimators=100, max_depth=10, class_weight="balanced",
            random_state=42),
        "gradient_boosting": HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=200, random_state=42),
    }


def evaluate(model, X, y):
    pred = model.predict(X)
    proba = model.predict_proba(X)[:, 1]
    return {
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
        "pr_auc": average_precision_score(y, proba),
    }
