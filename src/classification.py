"""Classification pipeline: data split, preprocessing, feature selection and models.
Adapted from my week 2-8 ETAI-Pipeline (src/preprocessing.py and src/model.py)."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.experimental import enable_iterative_imputer   # noqa: F401
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    AdaBoostClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier, RandomForestClassifier,
)
from sklearn.feature_selection import SelectFromModel, SelectKBest, SelectorMixin, f_classif
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder, RobustScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from src.features import CustomerHistory


#data split
def split_features_target(df: pd.DataFrame, config: dict):
    """returns (X, y). y is none when the target is not there (test.csv, client input).
    ids, the date and BOTH targets never become features"""
    d = config["data"]
    target = d["target_classification"]
    y = df[target] if target in df.columns else None
    never_features = [d["id_column"], target, d["target_regression"]]
    X = df.drop(columns=[c for c in never_features if c in df.columns])
    return X, y


def time_holdout_split(df: pd.DataFrame, date_column: str, holdout_fraction: float): #replacing slit_dev_test
    """sorts by date and returns (development, holdout): the most recent holdout_fraction
    of rows is the hold-out, locked until the final evaluation (test.csv is later in time too)."""
    df = df.sort_values(date_column, kind="stable").reset_index(drop=True)  # 80% dev / 20% hold-out
    cut = int(round(len(df) * (1 - holdout_fraction)))
    return df.iloc[:cut].reset_index(drop=True), df.iloc[cut:].reset_index(drop=True)


class DayGapSplit:
    """Time-ordered CV with a gap in DAYS: a training row is kept only if
    train_date + gap_days < first validation date (target looks 90 days ahead)."""
    def __init__(self, n_splits=5, gap_days=90, date_column="purchase_date"):
        self.n_splits, self.gap_days, self.date_column = n_splits, gap_days, date_column

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits

    def split(self, X, y=None, groups=None):
        dates = pd.to_datetime(X[self.date_column]).to_numpy()
        for train_idx, val_idx in TimeSeriesSplit(n_splits=self.n_splits).split(X):
            cutoff = dates[val_idx].min() - np.timedelta64(self.gap_days, "D")
            yield train_idx[dates[train_idx] < cutoff], val_idx


def make_cv(cv_config: dict):
    return DayGapSplit(cv_config["n_splits"], cv_config.get("gap_days", 0))


#preprocessing
_SCALERS = {"none": "passthrough", "standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}
_ENCODERS = {
    "onehot": lambda min_freq: OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_freq,
                                             sparse_output=False),
    "ordinal": lambda min_freq: OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)

}

# week 10: numeric imputers, one per `numeric_strategy` (scaled first, then imputed)
_NUMERIC_IMPUTERS = {
    "median": lambda cfg, seed: SimpleImputer(strategy="median", add_indicator=cfg.get("missing_indicators", False)),
    "knn": lambda cfg, seed: KNNImputer(n_neighbors=cfg.get("n_neighbors", 5)),
    "iterative": lambda cfg, seed: IterativeImputer(max_iter=cfg.get("max_iter", 10), random_state=seed),
    "random_forest": lambda cfg, seed: IterativeImputer(
        estimator=RandomForestRegressor(n_estimators=cfg.get("n_estimators", 50), min_samples_leaf=5,
                                        random_state=seed, n_jobs=-1),
        max_iter=cfg.get("max_iter", 10), random_state=seed),
}
# week 10: numeric imputers, one per `numeric_strategy` (scaled first, then imputed)
_NUMERIC_IMPUTERS = {
    "median": lambda cfg, seed: SimpleImputer(strategy="median", add_indicator=cfg.get("missing_indicators", False)),
    "knn": lambda cfg, seed: KNNImputer(n_neighbors=cfg.get("n_neighbors", 5)),
    "iterative": lambda cfg, seed: IterativeImputer(max_iter=cfg.get("max_iter", 10), random_state=seed),
    "random_forest": lambda cfg, seed: IterativeImputer(
        estimator=RandomForestRegressor(n_estimators=cfg.get("n_estimators", 50), min_samples_leaf=5,
                                        random_state=seed, n_jobs=-1),
        max_iter=cfg.get("max_iter", 10), random_state=seed),
}




def build_preprocessor(preprocessing_config: dict) -> ColumnTransformer:
    """Impute + scale the numeric columns, impute + encode the categorical ones.
    Fitted on the training fold only, through the surrounding Pipeline."""
    scaler = _SCALERS[preprocessing_config["scaler"]]
    scaler = scaler() if callable(scaler) else scaler
    encoder = _ENCODERS[preprocessing_config["encoder"]](preprocessing_config.get("min_frequency"))

    strategy = preprocessing_config.get("numeric_strategy", "median")
    if strategy not in _NUMERIC_IMPUTERS:
        raise ValueError(f"Unknown numeric_strategy: {strategy}. Options: {list(_NUMERIC_IMPUTERS)}")
    numeric_pipeline = Pipeline([                     # week 10: scale first, then impute
    strategy = preprocessing_config.get("numeric_strategy", "median")
    if strategy not in _NUMERIC_IMPUTERS:
         raise ValueError(f"Unknown numeric_strategy: {strategy}. Options: {list(_NUMERIC_IMPUTERS)}")

    numeric_pipeline = Pipeline([
        ("scale", scaler),
        ("impute", _NUMERIC_IMPUTERS[strategy](preprocessing_config, preprocessing_config.get("random_state"))),
        ("impute", _NUMERIC_IMPUTERS[strategy](preprocessing_config, preprocessing_config.get("random_state"))),
        
    ])
    categorical_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
        ("encode", encoder),
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipeline, preprocessing_config["numeric_features"]),
        ("categorical", categorical_pipeline, preprocessing_config["categorical_features"]),
    ])

#models
_MODELS = {
    "dummy": DummyClassifier,                       #floor- always the most frequent class
    "logistic_regression": LogisticRegression,
    "naive_bayes": GaussianNB,
    "decision_tree": DecisionTreeClassifier,
    "random_forest": RandomForestClassifier,
    "adaboost": AdaBoostClassifier,
    "gradient_boosting": GradientBoostingClassifier,
    "hist_gradient_boosting": HistGradientBoostingClassifier,
    "xgboost": XGBClassifier,
}


def build_model(model_config: dict):
    model_type = model_config["type"]
    if model_type not in _MODELS:
        raise ValueError(f"Unknown model type: {model_type}. Options: {list(_MODELS)}")
    return _MODELS[model_type](**(model_config.get("params") or {}))


class VoteSelector(SelectorMixin, BaseEstimator):
    """keeps the features chosen by at least `min_votes` of three models (random forest and
    gradient boosting: above-average importance; L1 logistic regression: non-zero coefficient)."""

    def __init__(self, min_votes: int = 2, random_state=None):  #task = classification | regression
        self.min_votes = min_votes
        self.random_state = random_state
       

    def fit(self, X, y):
       
        forest = RandomForestClassifier(n_estimators=200, min_samples_leaf=20, random_state=self.random_state, n_jobs=-1).fit(X, y)
        booster = GradientBoostingClassifier(random_state=self.random_state).fit(X, y)
        lasso = LogisticRegression(l1_ratio=1.0, C=0.01, solver="liblinear").fit(X, y)
        self.votes_ = ((forest.feature_importances_ > forest.feature_importances_.mean()).astype(int)
                    + (booster.feature_importances_ > booster.feature_importances_.mean())
                    + (np.abs(lasso.coef_[0]) > 1e-8))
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
        return SelectKBest(f_classif, k=selection_config.get("k", 15))
    if method == "from_model":
        forest = RandomForestClassifier(n_estimators=200, min_samples_leaf=20, random_state=seed, n_jobs=-1)
        return SelectFromModel(forest, threshold=selection_config.get("threshold", "mean"))
    raise ValueError(f"Unknown feature_selection.method: {method}. Options: vote, kbest, from_model")


def build_pipeline(config: dict, memory=None) -> Pipeline:
    """(customer history) -> preprocessing -> (feature selection) -> model, as ONE Pipeline:
    every learned step is re-fit on the training part of each fold."""
    c = config["classification"]
    steps = []
    prep_config = dict(c["preprocessing"])
    history = c.get("customer_history", {})
    if history.get("enabled", False):
        steps.append(("history", CustomerHistory(config["data"]["customer_column"], config["data"]["date_column"],
                                                 history.get("horizon_days", 90), history.get("smoothing", 5))))
        prep_config["numeric_features"] = prep_config["numeric_features"] + CustomerHistory.FEATURES
    steps.append(("prep", build_preprocessor(prep_config)))
    if c.get("feature_selection", {}).get("enabled", False):
        steps.append(("select", build_selector(c["feature_selection"])))
    steps.append(("model", build_model(c["model"])))
    return Pipeline(steps, memory=memory)

