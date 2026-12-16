"""Batch prediction for test.csv and the client interface."""
import os
import json
import numpy as np

import joblib
import pandas as pd

from src.data import load_clean
from src.cleaning import clean_customers, clean_dataset
from src.classification import split_features_target, time_holdout_split
from src.train_classification import prepare_rows
from src.explain import explain_purchase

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

def predict_regression(rows: pd.DataFrame, customers: pd.DataFrame, config: dict) -> pd.DataFrame:
    """ID and expected spend in the next 90 days (EUR) for EVERY row. `rows` are purchases already cleaned.
    The model was trained on returners only: use the answer only for rows predicted to return."""
    path = os.path.join(config["paths"]["models"], "regressor.joblib")
    if not os.path.exists(path):
        raise SystemExit(f"Error: {path} not found. Train it first: python main.py train --task regression")
    prepared = prepare_rows(rows, customers, config)
    X, _ = split_features_target(prepared, config)

    model = joblib.load(path)
    id_column = config["data"]["id_column"]
    return pd.DataFrame({id_column: prepared[id_column].to_numpy(),
                         config["data"]["target_regression"]: model.predict(X)})   # the model undoes log1p itself


def predict_batch(config: dict) -> None:
    """`python main.py predict`: writes the Kaggle submission, one row for every ID of test.csv,
    and the regression predictions (expected spend) of the rows predicted to return."""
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

    target = config["data"]["target_classification"]
    returners = result[result[target] == 1]
    if not os.path.exists(os.path.join(config["paths"]["models"], "regressor.joblib")):
        print("Regression predictions skipped: models/regressor.joblib not found. "
              "Train it first: python main.py train --task regression")
        return
    spend = predict_regression(test[test[id_column].isin(returners[id_column])], customers, config)
    regression = returners[[id_column, target]].merge(spend, on=id_column)
    path = config["paths"]["regression_predictions"]
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    regression.to_csv(path, index=False)
    print(f"{len(regression)} regression predictions (rows predicted to return) -> {path}")

def read_purchase(path: str, config: dict) -> pd.DataFrame:
    """One purchase from a JSON file -> a one-row table with every column of a purchase (missing = empty)."""
    with open(path, encoding="utf-8") as f:
        purchase = json.load(f)
    data, settings = config["data"], config["client"]
    # the training file tells us which columns a purchase has, and which of them are numbers
    sample = pd.read_csv(data["train"], nrows=200).drop(
        columns=[data["target_classification"], data["target_regression"]])

    unknown = sorted(set(purchase) - set(sample.columns))
    if unknown:
        raise SystemExit(f"Error: unknown field(s) in {path}: {unknown}")
    missing = [c for c in settings["required_fields"] if purchase.get(c) is None]
    if missing:
        raise SystemExit(f"Error: required field(s) missing in {path}: {missing}")

    row = {c: purchase.get(c) for c in sample.columns}
    if row["prior_purchase_count"] == 0:          # new customer: no history yet
        for c in settings["zero_when_new"]:
            if row[c] is None:
                row[c] = 0

    df = pd.DataFrame([row])
    for c in sample.columns:
        if c == data["date_column"]:
            if pd.isna(pd.to_datetime(df[c], errors="coerce")).any():
                raise SystemExit(f"Error: '{c}' is not a valid date (use YYYY-MM-DD).")
        elif pd.api.types.is_numeric_dtype(sample[c]):
            try:
                df[c] = pd.to_numeric(df[c]).astype(float)
            except (ValueError, TypeError):
                raise SystemExit(f"Error: '{c}' must be a number, got {purchase.get(c)!r}.")
        else:                                     # text column
            df[c] = df[c].astype(object).where(df[c].notna(), np.nan)
    return df

def predict_client(path: str, config: dict) -> None:
    """`python main.py client --input purchase.json`: the answer for one new purchase."""
    data = config["data"]
    purchase = read_purchase(path, config)
    clean, _ = clean_dataset(purchase, config)

    unused = set(data["drop_columns"]) | {data["id_column"]}
    used = [c for c in purchase.columns if c not in unused]
    invalid = [c for c in used if purchase[c].notna().iloc[0] and clean[c].isna().iloc[0]]
    empty = [c for c in used if purchase[c].isna().iloc[0]]
    bad_required = [c for c in invalid if c in config["client"]["required_fields"]]
    if bad_required:
        raise SystemExit(f"Error: invalid value in required field(s): {bad_required}")

    customers = clean_customers(pd.read_csv(data["customers"]))
    result = predict_classification(clean, customers, config).iloc[0]

    customer = int(purchase[data["customer_column"]].iloc[0])
    kind = "new customer" if clean["prior_purchase_count"].iloc[0] == 0 else "returning customer"
    returns = result[data["target_classification"]] == 1

    print(f"\nCustomer {customer} ({kind})")
    print(f"Probability of buying again within 90 days: {result['probability']:.0%}")
    print(f"Decision: {'WILL return' if returns else 'will NOT return'} "
          f"(threshold {config['classification']['threshold']})")
    
    model = joblib.load(os.path.join(config["paths"]["models"], "classifier.joblib"))
    train, _, _, _ = load_clean(config)          # background: the same development rows as in training
    dev, _ = time_holdout_split(prepare_rows(train, customers, config), data["date_column"],
                                config["cv"]["holdout_fraction"])
    X_dev, _ = split_features_target(dev, config)
    row, _ = split_features_target(prepare_rows(clean, customers, config), config)
    print(explain_purchase(model, X_dev, row, config))

    if returns:
        spend = predict_regression(clean, customers, config)[config["data"]["target_regression"]].iloc[0]
        print(f"Expected spend in the next 90 days: {spend:,.0f} EUR")
    if invalid:
        print(f"Warning: invalid value(s) ignored: {', '.join(invalid)}")
    if empty:
        print(f"Note: {len(empty)} field(s) were not provided and were estimated, so the answer is less reliable.")
    if customer not in set(customers[data["customer_column"]]):
        print("Note: this customer is not in clientes.csv.")