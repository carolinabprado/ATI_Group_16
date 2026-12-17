"""Regression pipeline for predicted returners.(repeat_purchase_90d == 1)"""

import numpy as np
import pandas as pd

from xgboost import XGBRegressor

from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from src.classification import DayGapSplit, build_preprocessor
from sklearn.dummy import DummyRegressor
from sklearn.feature_selection import SelectFromModel, SelectKBest, f_regression
from sklearn.ensemble import (
   GradientBoostingRegressor, HistGradientBoostingRegressor, RandomForestRegressor, 
)
from src.features import CustomerHistory
from sklearn.model_selection import TimeSeriesSplit
from sklearn.tree import DecisionTreeRegressor


def make_cv(cv_config: dict):
    """time-ordered CV with a gap in DAYS (same as the classification); each validation block has `test_size` rows"""
    return DayGapSplit(cv_config["n_splits"], cv_config.get("gap_days", 0), test_size=cv_config.get("test_size"))


def split_features_target(df: pd.DataFrame, config: dict):
    """returns (X, y). y is none when the target is not there (test.csv, client input).
    ids, the date and BOTH targets never become features"""
    d = config["data"]
    target = d["target_regression"]
    y = df[target] if target in df.columns else None
    never_features = [d["id_column"], target, d["target_classification"]]
    X = df.drop(columns=[c for c in never_features if c in df.columns])
    return X, y


def build_selector(selection_config: dict):
    method = selection_config.get("method", "from_model")
    seed = selection_config.get("random_state")
    if method == "kbest":
        return SelectKBest(f_regression, k=selection_config.get("k", 15))
    if method == "from_model":
        forest = RandomForestRegressor(n_estimators=200, min_samples_leaf=20, random_state=seed, n_jobs=-1)
        return SelectFromModel(forest, threshold=selection_config.get("threshold", "mean"))
    raise ValueError(f"Unknown feature_selection.method: {method}. Options: kbest, from_model")


_MODELS = {
    "dummy": DummyRegressor,                       # baseline: always predicts the mean/median of y in the train
    "decision_tree": DecisionTreeRegressor,
    "random_forest": RandomForestRegressor,
    "gradient_boosting": GradientBoostingRegressor,
    "hist_gradient_boosting": HistGradientBoostingRegressor,
    "xgboost": XGBRegressor,
}


def build_model(model_config:dict):
    model_type = model_config["type"]
    if model_type not in _MODELS:
        raise ValueError(f"Unknown model type: {model_type}. Options: {list(_MODELS)}")
    return _MODELS[model_type](**(model_config.get("params") or {}))


def build_regression_pipeline(config, memory=None):
    """(customer history) -> preprocessing -> (feature selection) -> model, as ONE Pipeline:"""
    r_config = config['regression']
    prep_config = dict(r_config['preprocessing'])       # copy: do not append to the shared config
    model = build_model(r_config["model"]) 

    steps = []
    history = r_config.get("customer_history", {})
    if history.get("enabled", False):
        steps.append(("history", CustomerHistory(config["data"]["customer_column"], config["data"]["date_column"],
                                                 history.get("horizon_days", 90), history.get("smoothing", 5))))
        prep_config["numeric_features"] = prep_config["numeric_features"] + CustomerHistory.FEATURES
    steps.append(("prep", build_preprocessor(prep_config)))
    
    if r_config.get("feature_selection", {}).get("enabled", False):
                steps.append(("select", build_selector(r_config["feature_selection"])))
                
    steps.append(("model", model))

    pipe = Pipeline(steps, memory=memory)

    if r_config['model']["log_target"]:
     
        return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)
    
    return pipe


def regression_rows(df, config):
    """Remove the samples with tha target == 0(not reoffended) and those with target(reoffended) but with no values on regression target """
    d = config["data"]
    return df[(df[d["target_classification"]] == 1) & df[d["target_regression"]].notna()]