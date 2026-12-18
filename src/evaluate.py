"""
Evaluation: time-ordered cross-validation of the whole pipeline, scored on several metrics,
with out-of-fold probabilities. Adapted from ETAI-Pipeline src/evaluate.py (weeks 4 and 7).
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score,
                             fbeta_score, get_scorer, make_scorer, precision_score, recall_score)
from sklearn.model_selection import cross_validate
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score

SHORT_NAMES = {"neg_root_mean_squared_error": "RMSE", "neg_mean_absolute_error": "MAE"}


def flip_neg_scores(fold_scores, selection_metric):
    """ Turning sklearn metrics's scores into positive values(RMSE, MAE)"""
    out = fold_scores.copy()
    for column in list(out.columns):
        if column.startswith('neg_') and column in SHORT_NAMES.keys():
            out[column] = -out[column]

            if column == selection_metric:  
                sets_columns = ['train','validation']
                if all(set_column in out.columns for set_column in sets_columns):
                    out[sets_columns] = -out[sets_columns]
                    out['gap'] = out['validation'] - out['train']
                if 'inner_best' in out.columns:
                    out['inner_best'] = -out['inner_best']      # same sign as validation (RMSE, not -RMSE)

    return out.rename(columns = SHORT_NAMES )

# the metrics that need a decision (0/1), not a probability
_AT_THRESHOLD = {"accuracy": accuracy_score, "balanced_accuracy": balanced_accuracy_score, "f1": f1_score,
                 "precision": precision_score, "recall": recall_score}


def _decide(metric, threshold: float):
    """The metric of the decision `probability >= threshold`."""
    return lambda y_true, proba: metric(y_true, (proba >= threshold).astype(int))


def build_scorers(metrics: list, threshold: float = None) -> dict:
    """
    {name: scorer} for scikit-learn metric names (`accuracy`, `roc_auc`, ...), plus `fbeta_<beta>`
    (e.g. `fbeta_2`: recall weighted twice as much as precision). With a `threshold`, the metrics
    that need a decision (accuracy, f1, ...) score "probability >= threshold" instead of the default 0.5.
    """
    scorers = {}
    for name in metrics:
        if name.startswith("fbeta_"):
            scorers[name] = make_scorer(fbeta_score, beta=float(name.split("_", 1)[1]), zero_division=0)
        elif threshold is not None and name in _AT_THRESHOLD:
            scorers[name] = make_scorer(_decide(_AT_THRESHOLD[name], threshold), response_method="predict_proba")
        else:
            scorers[name] = get_scorer(name)
    return scorers


def cross_validate_pipeline(pipeline, X, y, cv, scorers: dict, selection_metric: str, n_jobs: int = 1, task: str = "classification"):
    """
    Fits a fresh copy of `pipeline` (preprocessing included) on each fold's training part and
    scores it on that fold's validation part, on every metric in `scorers`.

    Returns (fold_scores, oof_pred):
      - fold_scores: one row per fold with the validation score of every metric, plus the
        train score and train-validation gap of `selection_metric`;
      - oof_pred: the out-of-fold prediction of every row, from the fold model that did not
        train on it: the probability of the positive class (classification) or the predicted
        value (regression). `cv` must be a partition (each row validated at most once); rows
        never validated stay NaN.
    """
    scores = cross_validate(pipeline, X, y, cv=cv, scoring=scorers, return_train_score=True,
                            return_estimator=True, return_indices=True, n_jobs=n_jobs)
    fold_scores = pd.DataFrame({"fold": range(1, cv.get_n_splits() + 1)})
    fold_scores["train"] = scores[f"train_{selection_metric}"]
    fold_scores["validation"] = scores[f"test_{selection_metric}"]
    fold_scores["gap"] = fold_scores["train"] - fold_scores["validation"]
    for name in scorers:
        fold_scores[name] = scores[f"test_{name}"]
    
    oof_pred = np.full(len(X), np.nan)       # time folds: the oldest block is never validated
    for model, val_idx in zip(scores["estimator"], scores["indices"]["test"]):
        if task == 'regression':
            oof_pred[val_idx] = model.predict(X.iloc[val_idx])
        else:            
            oof_pred[val_idx] = model.predict_proba(X.iloc[val_idx])[:, 1]

    return fold_scores, oof_pred


def cv_report(fold_scores: pd.DataFrame, metrics: list, selection_metric: str, title: str) -> str:
    """Per-fold table and the mean and std of every metric, as text."""
    lines = [
        f"{title} ({len(fold_scores)} time-ordered folds, selection metric: {selection_metric})",
        "",
        fold_scores.to_string(index=False, float_format=lambda v: f"{v:.3f}"),
        "",
        fold_scores[metrics].agg(["mean", "std"]).T.to_string(float_format=lambda v: f"{v:.3f}"),
        f"\n{selection_metric}: train-validation gap mean = {fold_scores['gap'].mean():+.3f}",
    ]
    return "\n".join(lines)


def oof_classification_report(y_true, oof_proba, threshold: float = 0.5) -> str:
    """Confusion matrix and classification report of the out-of-fold predictions, as text."""
    validated = ~np.isnan(oof_proba)
    y_true, oof_proba = np.asarray(y_true)[validated], oof_proba[validated]
    y_pred = (oof_proba >= threshold).astype(int)
    cm = pd.DataFrame(confusion_matrix(y_true, y_pred), index=["true 0", "true 1"],
                      columns=["predicted 0", "predicted 1"])
    return (f"Out-of-fold predictions, development set (validated rows only) (threshold {threshold}):\n\n"
            f"{cm.to_string()}\n\n{classification_report(y_true, y_pred, zero_division=0)}")

def oof_regression_report(y_true, oof_pred) -> str:
    
    validated = ~np.isnan(oof_pred)
    y_true, y_pred = np.asarray(y_true)[validated], oof_pred[validated]

    report_metrics = (f"RMSE: {root_mean_squared_error(y_true, y_pred):.1f}   "
               f"MAE: {mean_absolute_error(y_true, y_pred):.1f}   "
               f"R2: {r2_score(y_true, y_pred):.3f}   ")
    
    return f"Out-of-fold predictions, development set (validated rows only):\n" + report_metrics

def corrected_paired_test(scores_a, scores_b, test_train_ratio: float) -> dict:
    """
    Corrected paired t-test (Nadeau & Bengio, 2003) for two models scored on the same CV folds.
    Folds share most of their training rows, so their scores are correlated and the plain
    t-test is overconfident; the variance of the differences is inflated by `test_train_ratio`
    (validation rows / training rows per fold: 1 / (k - 1) for k-fold).

    Returns the mean difference (a - b), the folds where a scores higher, t and the two-sided
    p-value.
    """
    diff = np.asarray(scores_a, dtype=float) - np.asarray(scores_b, dtype=float)
    k = len(diff)
    se = np.sqrt((1 / k + test_train_ratio) * diff.var(ddof=1))
    t = float(diff.mean() / se) if se > 0 else 0.0
    p_value = float(2 * stats.t.sf(abs(t), df=k - 1))
    return {"mean_diff": float(diff.mean()), "wins": f"{int((diff > 0).sum())}/{k}", "t": t, "p_value": p_value}

