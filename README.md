# Predictive maintenance: from model to deployment
Predict whether a machine is about to fail from its sensor readings, so it can be serviced first.

    Data -> MLflow tracking -> Registry + API -> Docker -> CI/CD -> Kubernetes
    Git and GitHub: every step is versioned, develop = latest version

## Data
AI4I 2020 Predictive Maintenance dataset (UCI, CC BY 4.0), a synthetic dataset of 10 000 rows.
Failure columns (TWF, HDF, PWF, OSF, RNF) and identifiers are removed to avoid leakage.

## Results (test set, 20 %)
| Model | Precision | Recall | F1 | PR AUC |
|---|---|---|---|---|
| Logistic regression | 0.14 | 0.82 | 0.24 | 0.39 |
| Random forest | 0.51 | 0.75 | 0.61 | 0.73 |
| **Gradient boosting (champion)** | 0.94 | 0.74 | 0.83 | 0.85 |

Accuracy is not used: failures are rare, so always predicting "no failure" would look excellent.

## Run
    pip install -r requirements-dev.txt
    python ci/entrainer_ci.py      # train, register, export
    pytest -v
    docker compose -f docker/docker-compose.yml up --build

API docs: http://localhost:8000/docs . MLflow: http://localhost:5000
To log runs in the compose MLflow server, set MLFLOW_TRACKING_URI=http://localhost:5000 before training.

## Kubernetes
    kubectl apply -f k8s/
The GHCR package must be public, or the cluster needs a pull secret.
