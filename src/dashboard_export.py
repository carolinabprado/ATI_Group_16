"""`python main.py dashboard`, step 1: the predictions of BOTH models for every purchase the dashboard shows.

split "train"      development rows, out-of-fold: each purchase is predicted by a model that never saw it
                   (the same time-ordered folds as the CV; the first block has no older data, so it is left out)
split "validation" the hold-out (most recent rows), predicted by models fitted on the development rows only
split "test"       test.csv, predicted by the saved final models (models/classifier.joblib, models/regressor.joblib)

The expected spend is given only for purchases predicted to return (probability >= classification.threshold).
Also writes LIME explanations (highest, median and mean test prediction of each model)."""
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

from src.classification import make_cv, split_features_target, time_holdout_split
from src.data import load_clean
from src.lime_explain import lime_explanations
from src.regression import regression_rows, repeat_reference
from src.regression import split_features_target as split_regression
from src.train_classification import prepare_rows

COLUMNS = ["split", "ID", "customer_id", "purchase_date", "proba_return", "predicted_return",
           "predicted_spend", "actual_return", "actual_spend"]


def _history_param(config: dict) -> str:
    return "regressor__history__reference" if config["regression"]["model"]["log_target"] else "history__reference"


def _fit_regressor(template, rows: pd.DataFrame, reference: pd.DataFrame, config: dict):
    """A fresh copy of the tuned regressor, fitted on the returners among `rows`."""
    returners = regression_rows(rows, config)
    X, y = split_regression(returners, config)
    model = clone(template)
    if config["regression"].get("customer_history", {}).get("enabled", False):
        model.set_params(**{_history_param(config): reference})
    return model.fit(X, y)


def _table(split: str, rows: pd.DataFrame, proba, spend, config: dict) -> pd.DataFrame:
    """One output block. `spend` is the regression prediction for EVERY row; it is kept only for returners."""
    d = config["data"]
    predicted = (np.asarray(proba) >= config["classification"]["threshold"]).astype(int)
    out = pd.DataFrame({"split": split, "ID": rows[d["id_column"]].to_numpy(),
                        "customer_id": rows[d["customer_column"]].to_numpy(),
                        "purchase_date": pd.to_datetime(rows[d["date_column"]]).dt.strftime("%Y-%m-%d").to_numpy(),
                        "proba_return": np.asarray(proba), "predicted_return": predicted,
                        "predicted_spend": np.where(predicted == 1, np.asarray(spend), np.nan)})
    target, spend_target = d["target_classification"], d["target_regression"]
    if target in rows.columns:                                  # not for test.csv
        out["actual_return"] = rows[target].to_numpy()
        out["actual_spend"] = np.where(rows[target].to_numpy() == 1, rows[spend_target].to_numpy(), np.nan)
    else:
        out["actual_return"] = np.nan
        out["actual_spend"] = np.nan
    return out[COLUMNS]


def export_predictions(config: dict):
    """Writes the predictions CSV. Returns (table, what the LIME step needs)."""
    d = config["data"]
    train, test, customers, _ = load_clean(config)
    train, test = prepare_rows(train, customers, config), prepare_rows(test, customers, config)
    dev, hold = time_holdout_split(train, d["date_column"], config["cv"]["holdout_fraction"])
    X_dev, y_dev = split_features_target(dev, config)
    X_hold, _ = split_features_target(hold, config)
    X_test, _ = split_features_target(test, config)

    models = config["paths"]["models"]
    classifier = joblib.load(os.path.join(models, "classifier.joblib"))
    regressor = joblib.load(os.path.join(models, "regressor.joblib"))
    reference_dev = repeat_reference(dev, config)

    # train: out-of-fold. Every fold: both models fitted on the older rows, predict the next block (for ALL its rows)
    proba = np.full(len(dev), np.nan)
    spend = np.full(len(dev), np.nan)
    for tr, va in make_cv(config["cv"]).split(X_dev):
        proba[va] = clone(classifier).fit(X_dev.iloc[tr], y_dev.iloc[tr]).predict_proba(X_dev.iloc[va])[:, 1]
        spend[va] = _fit_regressor(regressor, dev.iloc[tr], reference_dev, config).predict(X_dev.iloc[va])
    seen = ~np.isnan(proba)
    print(f"train (out-of-fold): {seen.sum()} of {len(dev)} development purchases "
          f"(the first block has no older data and is left out)")
    blocks = [_table("train", dev[seen], proba[seen], spend[seen], config)]

    # validation: the hold-out, models fitted on the development rows only
    clf_dev = clone(classifier).fit(X_dev, y_dev)
    reg_dev = _fit_regressor(regressor, dev, reference_dev, config)
    blocks.append(_table("validation", hold, clf_dev.predict_proba(X_hold)[:, 1], reg_dev.predict(X_hold), config))

    # test: the saved final models
    blocks.append(_table("test", test, classifier.predict_proba(X_test)[:, 1], regressor.predict(X_test), config))

    table = pd.concat(blocks, ignore_index=True)
    path = config["dashboard"]["predictions"]
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    table.to_csv(path, index=False)
    print(f"{len(table)} purchases -> {path}\n" + table.groupby("split").agg(
        purchases=("ID", "size"), predicted_to_return=("predicted_return", "sum")).to_string())
    X_train, _ = split_features_target(train, config)      # the background of LIME: all training purchases
    return table, (X_train, X_test, classifier, regressor)


def _pick(values: pd.Series) -> dict:
    """The highest value, the one closest to the median and the one closest to the mean (index labels)."""
    return {"highest": values.idxmax(),
            "median": (values - values.median()).abs().idxmin(),
            "mean": (values - values.mean()).abs().idxmin()}


def export_explanations(table: pd.DataFrame, extra, config: dict) -> None:
    """LIME for the highest, median and mean test prediction of each model (test rows: the models never saw them)."""
    X_background, X_test, classifier, regressor = extra
    lime_config = config["dashboard"]
    test_table = table[table["split"] == "test"].reset_index(drop=True)
    X_test = X_test.reset_index(drop=True)
    seed, rules = config["seed"], lime_config.get("lime_rules", 5)

    picked = {"classification": _pick(test_table["proba_return"]),
              "regression": _pick(test_table["predicted_spend"].dropna())}     # only predicted returners
    pipelines = {"classification": (classifier, config["classification"]["preprocessing"]),
                 "regression": (regressor, config["regression"]["preprocessing"])}
    rows = []
    for mode, which in picked.items():
        pipeline, preprocessing = pipelines[mode]
        explanations = lime_explanations(pipeline, X_background, X_test.loc[list(which.values())], preprocessing,
                                         mode, rules, seed)
        for (name, i), e in zip(which.items(), explanations):
            for rank, (rule, weight) in enumerate(e.as_list(), start=1):
                rows.append({"split": "test", "ID": test_table.loc[i, "ID"], "model": mode, "which": name,
                             "rank": rank, "rule": rule, "weight": weight, "fidelity_r2": e.score})
    out = pd.DataFrame(rows)
    path = lime_config["explanations"]
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    out.to_csv(path, index=False)
    print(f"LIME: {out[['model', 'ID']].drop_duplicates().shape[0]} explanations -> {path}")
