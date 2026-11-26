"""Batch prediction for test.csv and the client interface."""
import os

import joblib
import pandas as pd

from src.classification import split_features_target
from src.train_classification import prepare_rows
from src.data import load_clean

def predict_classification(rows: pd.DataFrame, customers: pd.DataFrame, config: dict) -> pd.DataFrame:
    """ID, probability and 0/1 decision for EVERY row. `rows` are purchases already cleaned."""
    prepared = prepare_rows(rows, customers, config)
    X, _ = split_features_target(prepared, config)

    model = joblib.load(os.path.join(config["paths"]["models"], "classifier.joblib"))
    probability = model.predict_proba(X)[:, 1]
    decision = (probability >= config["classification"]["threshold"]).astype(int)

    id_column = config["data"]["id_column"]
    return pd.DataFrame({id_column: prepared[id_column].to_numpy(),
                         "probability": probability,
                         config["data"]["target_classification"]: decision})

def predict_batch(config: dict) -> None:
    """`python main.py predict`: writes the Kaggle submission, one row for every ID of test.csv."""
    _, test, customers, _ = load_clean(config)
    result = predict_classification(test, customers, config)

    id_column = config["data"]["id_column"]
    submission = result[[id_column, config["data"]["target_classification"]]]

    raw_ids = pd.read_csv(config["data"]["test"])[id_column]
    if (len(submission) != len(raw_ids) or not submission[id_column].is_unique
            or set(submission[id_column]) != set(raw_ids)):
        raise ValueError("The submission must contain every test ID exactly once.")

    path = config["paths"]["submission"]
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    submission.to_csv(path, index=False)
    print(f"{len(submission)} predictions -> {path}")