"""Regression pipeline for predicted returners.(repeat_purchase_90d == 1)"""
# src/regression.py (esboço)
import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from src.classification import build_preprocessor
from sklearn.dummy import DummyRegressor
from sklearn.feature_selection import SelectFromModel, SelectKBest, SelectorMixin, f_regression
from sklearn.ensemble import (
   GradientBoostingRegressor, HistGradientBoostingRegressor, RandomForestRegressor, 
)
from src.features import CustomerHistory, RepeatHistory
from src.classification import DayGapSplit
from sklearn.linear_model import Ridge, Lasso
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.base import BaseEstimator
import pandas as pd


def make_cv(cv_config: dict):
    """time-ordered CV: each fold trains on older rows and validates on the next block (`test_size` rows).
    The rows must already be sorted by date. `gap_days` = days left out between train and validation
    (same splitter as the classification)."""
    return DayGapSplit(cv_config["n_splits"], cv_config.get("gap_days", 0), test_size=cv_config.get("test_size"))


def repeat_reference(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """customer, date and 0/1 repeat flag of ALL purchases in `df` (returners and non-returners):
    the table the regression's customer history is built from."""
    d = config["data"]
    return pd.DataFrame({d["customer_column"]: df[d["customer_column"]].to_numpy(),
                         d["date_column"]: df[d["date_column"]].to_numpy(),
                         "repeat": df[d["target_classification"]].to_numpy()})


def split_features_target(df: pd.DataFrame, config: dict):
    """returns (X, y). y is none when the target is not there (test.csv, client input).
    ids, the date and BOTH targets never become features"""
    d = config["data"]
    target = d["target_regression"]
    y = df[target] if target in df.columns else None
    never_features = [d["id_column"], target, d["target_classification"]]
    X = df.drop(columns=[c for c in never_features if c in df.columns])
    return X, y

class VoteSelector(SelectorMixin, BaseEstimator):
    """keeps the features chosen by at least `min_votes` of three models (random forest and
    gradient boosting: above-average importance; Lasso(L1 linear regression): non-zero coefficient)."""

    def __init__(self, min_votes: int = 2, random_state=None):
        self.min_votes = min_votes
        self.random_state = random_state
       

    def fit(self, X, y):
        forest = RandomForestRegressor(n_estimators=200, min_samples_leaf=20, random_state=self.random_state, n_jobs=-1).fit(X, y)
        booster = GradientBoostingRegressor(random_state=self.random_state).fit(X, y)
        lasso = Lasso(alpha=0.05).fit(X, y)
        self.votes_ = ((forest.feature_importances_ > forest.feature_importances_.mean()).astype(int)
                       + (booster.feature_importances_ > booster.feature_importances_.mean())
                       + (np.abs(lasso.coef_) > 1e-8))
        self.support_ = self.votes_ >= self.min_votes
        return self

    def _get_support_mask(self):
        return self.support_


def build_selector(selection_config: dict):

    method = selection_config.get("method", "vote")
    seed = selection_config.get("random_state")
    if method == "vote":
        return VoteSelector(min_votes=selection_config.get("min_votes", 2), random_state=seed)
    if method == "kbest":
        return SelectKBest(f_regression, k=selection_config.get("k", 15))
    if method == "from_model":
        forest = RandomForestRegressor(n_estimators=200, min_samples_leaf=20, random_state=seed, n_jobs=-1)
        return SelectFromModel(forest, threshold=selection_config.get("threshold", "mean"))
    raise ValueError(f"Unknown feature_selection.method: {method}. Options: vote, kbest, from_model")

#models
_MODELS = {
    "dummy": DummyRegressor,                       # baseline: Always predict the median/mean  of y in the train
    "ridge": Ridge,                                # linear regression  with L2 penalization(transforms low coefficients into near-zero values.) 
    "random_forest": RandomForestRegressor,
    "hist_gb": HistGradientBoostingRegressor,
    "xgboost": XGBRegressor,
    "lightgbm": LGBMRegressor
}

def build_model(model_config:dict):
    model_type = model_config["type"]
    if model_type not in _MODELS:
        raise ValueError(f"Unknown model type: {model_type}. Options: {list(_MODELS)}")
    return _MODELS[model_type](**(model_config.get("params") or {}))

def build_regression_pipeline(config, reference, memory=None):
    """(customer history) -> preprocessing -> (feature selection) -> model, as ONE Pipeline.
    `reference` = repeat_reference(...) of ALL rows of the fitting data (see RepeatHistory)."""
    r_config = config['regression']
    prep_config = dict(r_config['preprocessing'])       # copy: do not append to the shared config
    model = build_model(r_config["model"]) 

    steps = []
    history = r_config.get("customer_history", {})
    if history.get("enabled", False):
        steps.append(("history", RepeatHistory(config["data"]["customer_column"], config["data"]["date_column"],
                                               history.get("horizon_days", 90), history.get("smoothing", 5),
                                               reference=reference)))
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