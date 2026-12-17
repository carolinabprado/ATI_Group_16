"""SHAP, global and per customer explanations."""

import os

import matplotlib
matplotlib.use("Agg")                     # save the figures to files, without opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.base import clone
from sklearn.inspection import permutation_importance

from src.features import CustomerHistory

def input_columns(preprocessing_config: dict) -> list:
    """The original columns the pipeline uses: numeric, categorical and the missingness flags."""
    return (preprocessing_config["numeric_features"] + preprocessing_config["categorical_features"]
            + [f"{c}_was_missing" for c in preprocessing_config.get("mnar_indicator_sources", [])])


def model_input(pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """The rows as the model receives them (every step before the model applied), with readable names."""
    # in class the whole pipeline gives the names; here the "history" step has none, so we ask "prep"
    names = [name.split("__", 1)[-1] for name in pipeline.named_steps["prep"].get_feature_names_out()]
    if "select" in pipeline.named_steps:
        names = pipeline.named_steps["select"].get_feature_names_out(names)
    return pd.DataFrame(pipeline[:-1].transform(X), columns=names, index=X.index)


def permutation_importances(pipeline, X, y, cv, scoring: str, columns: list, n_repeats: int = 5,
                            random_state=None) -> pd.DataFrame:
    """
    How much `scoring` drops when one column is shuffled, measured on the validation
    rows of each fold by a copy of the pipeline fitted on that fold's training rows.
    """
    drops = []
    for train_idx, val_idx in cv.split(X, y):
        fitted = clone(pipeline).fit(X.iloc[train_idx], y.iloc[train_idx])
        # not in class: the history columns are created inside the pipeline, so we run that step
        # first, shuffle its output, and let the remaining steps predict
        X_val, rest = X.iloc[val_idx], fitted
        if "history" in fitted.named_steps:
            X_val, rest = fitted.named_steps["history"].transform(X_val), fitted[1:]
        result = permutation_importance(rest, X_val[columns], y.iloc[val_idx], scoring=scoring,
                                        n_repeats=n_repeats, random_state=random_state)
        drops.append(result.importances_mean)
    drops = np.array(drops)
    return (pd.DataFrame({"importance": drops.mean(axis=0), "std": drops.std(axis=0, ddof=1)}, index=columns)
            .sort_values("importance", ascending=False))


def shap_explanation(pipeline, X, X_background, n_background: int = 100, random_state=None,
                     task: str = "classification") -> shap.Explanation:
    """
    SHAP values for the rows of `X`: the base value (average over the background rows) plus the
    contributions equals the model's output: the probability of the positive class
    (classification) or the predicted value in the target's own unit, EUR (regression).
    """
    Z = model_input(pipeline, X)
    background = model_input(pipeline, X_background.sample(min(n_background, len(X_background)),
                                                           random_state=random_state))
    model = pipeline[-1]
    classification = task == "classification"
    try:
        explanation = shap.TreeExplainer(model, data=background,
                                         model_output="probability" if classification else "raw")(Z)
    except Exception:                                   # a model TreeExplainer doesn't support
        predict = (lambda z: model.predict_proba(z)[:, 1]) if classification else model.predict
        explainer = shap.Explainer(predict, background.to_numpy(),
                                   feature_names=list(Z.columns), seed=random_state)
        explanation = explainer(Z.to_numpy())
    if explanation.values.ndim == 3:                    # one set of values per class: keep the positive class
        explanation = explanation[:, :, 1]
    return explanation

def group_by_variable(explanation, pipeline, X: pd.DataFrame, categorical: list) -> shap.Explanation:
    """
    Not a class function, but the class rule: one variable split in several columns (here by the
    one-hot encoder) has its SHAP values added up. `data` gets the original values of each row.
    """
    original = pipeline.named_steps["history"].transform(X) if "history" in pipeline.named_steps else X
    names = [next((c for c in categorical if name.startswith(c + "_")), name) for name in explanation.feature_names]
    totals = pd.DataFrame(explanation.values, columns=names).T.groupby(level=0, sort=False).sum().T
    return shap.Explanation(values=totals.to_numpy(), base_values=explanation.base_values,
                            data=original[list(totals.columns)].to_numpy(dtype=object),
                            feature_names=list(totals.columns))


def plot_rankings(table: pd.DataFrame, metric: str, path: str, unit: str = "the probability") -> None:
    """Saves the two global rankings side by side: permutation importance and mean |SHAP|."""
    table = table.iloc[::-1]
    fig, (left, right) = plt.subplots(1, 2, sharey=True, figsize=(11, 0.4 * len(table) + 1.6))
    left.barh(table.index, table["importance"].fillna(0), xerr=table["std"].fillna(0), color="#2a78d6")
    left.axvline(0, color="grey", linewidth=0.8)
    left.set_xlabel(f"drop in {metric} when the column is shuffled")
    left.set_title("Permutation importance: helps the model be right")
    right.barh(table.index, table["mean_abs_shap"].fillna(0), color="#eb6834")
    right.set_xlabel(f"mean |SHAP| (change in {unit})")
    right.set_title("SHAP: moves the predictions")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def explain_global(pipeline, X, y, cv, config: dict, out_dir: str, top: int = 15,
                   task: str = "classification") -> str:
    """
    Saves the global explanations of the fitted pipeline to `out_dir` and returns a report
    comparing the two rankings. The plots show the `top` variables (there are too many for all).
    """
    explain_config = config["explain"]
    seed = explain_config.get("random_state")
    preprocessing = config[task]["preprocessing"]
    metric = config[task]["selection_metric"]
    unit = "the probability" if task == "classification" else "EUR"
    os.makedirs(out_dir, exist_ok=True)

    columns = input_columns(preprocessing)
    if "history" in pipeline.named_steps:
        columns = columns + CustomerHistory.FEATURES
    importances = permutation_importances(pipeline, X, y, cv, metric, columns,
                                          explain_config.get("n_repeats", 5), seed)
    sample = X.sample(min(explain_config.get("n_rows", 1000), len(X)), random_state=seed)
    explanation = shap_explanation(pipeline, sample, X, explain_config.get("n_background", 100), seed, task)
    explanation = group_by_variable(explanation, pipeline, sample, preprocessing["categorical_features"])
    mean_abs_shap = pd.Series(np.abs(explanation.values).mean(axis=0), index=explanation.feature_names)

    best = importances.head(top)[::-1]
    ax = best["importance"].plot.barh(xerr=best["std"], color="#2a78d6", figsize=(9, 6))
    ax.set_xlabel(f"drop in {metric} when the column is shuffled")
    ax.set_title("Permutation importance (validation rows of each fold)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "permutation_importance.png"), dpi=150)
    plt.close("all")
    for name, plot, title in [("shap_bar", shap.plots.bar, "SHAP: average effect of each variable"),
                              ("shap_beeswarm", shap.plots.beeswarm, "SHAP: effect of each variable, one point per purchase")]:
        plot(explanation, max_display=top, show=False)
        plt.gcf().suptitle(title)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"{name}.png"), dpi=150, bbox_inches="tight")
        plt.close("all")

    table = importances.join(mean_abs_shap.rename("mean_abs_shap"), how="outer")
    table = table.sort_values("importance", ascending=False)
    plot_rankings(table.head(top), metric, os.path.join(out_dir, "rankings.png"), unit)
    return ("\nGlobal explanations of the final model\n"
            f"Permutation importance: drop in {metric} on the validation rows of each fold.\n"
            f"mean |SHAP|: average change in {unit}, on {len(sample)} development rows.\n"
            + table.to_string(float_format=lambda v: f"{v:.4f}", na_rep="")
            + f"\nPlots: {out_dir}\n")


def explain_rows(pipeline, X, rows: pd.DataFrame, config: dict, out_dir: str,
                 task: str = "classification") -> str:
    """
    Explains each row of `rows` (its index names the files) with a SHAP waterfall, saved to
    `out_dir`, and returns a report. `X` gives the background: what "an average purchase" looks like.
    """
    if rows.empty:
        return ""
    explain_config = config["explain"]
    seed = explain_config.get("random_state")
    categorical = config[task]["preprocessing"]["categorical_features"]
    os.makedirs(out_dir, exist_ok=True)

    explanation = shap_explanation(pipeline, rows, X, explain_config.get("n_background", 100), seed, task)
    explanation = group_by_variable(explanation, pipeline, rows, categorical)
    if task == "classification":
        predictions, what, fmt = pipeline.predict_proba(rows)[:, 1], "probability", ".3f"
    else:                                   # the expected spend, in EUR
        predictions, what, fmt = pipeline.predict(rows), "expected spend (EUR)", ",.0f"

    report = f"\nLocal explanations ({what})\n"
    for i, row_id in enumerate(rows.index):
        person = explanation[i]
        shap.plots.waterfall(person, max_display=10, show=False)
        plt.gcf().suptitle(f"SHAP: purchase {row_id}, {what} {predictions[i]:{fmt}}", y=1.02)
        plt.savefig(os.path.join(out_dir, f"shap_waterfall_{row_id}.png"), dpi=150, bbox_inches="tight")
        plt.close("all")

        contributions = pd.Series(explanation.values[i], index=explanation.feature_names)
        top = contributions.reindex(contributions.abs().sort_values(ascending=False).index)[:5]
        report += (f"\nPurchase {row_id}: {what} {predictions[i]:{fmt}}\n"
                   f"  SHAP (base {explanation.base_values[i]:{fmt}} + contributions = {what}):\n"
                   + "".join(f"    {name:<30s} {value:+{fmt}}\n" for name, value in top.items()))
    return report + f"\nPlots: {out_dir}\n"

def explain_purchase(pipeline, X_background, row: pd.DataFrame, config: dict) -> str:
    """The things that moved this one purchase's probability the most (SHAP, in percentage points)."""
    explain_config = config["explain"]
    settings = config["client"]["explanation"]
    categorical = config["classification"]["preprocessing"]["categorical_features"]
    explanation = shap_explanation(pipeline, row, X_background, explain_config.get("n_background", 100),
                                   explain_config.get("random_state"))
    person = group_by_variable(explanation, pipeline, row, categorical)[0]
    contributions = pd.Series(person.values, index=person.feature_names)
    values = pd.Series(person.data, index=person.feature_names)
    top = contributions.reindex(contributions.abs().sort_values(ascending=False).index)[:settings["top"]]

    lines = [f"Why (an average purchase has {person.base_values:.0%}):"]
    for name, push in top.items():
        value = values[name]
        if pd.isna(value):
            value = "unknown"
        elif isinstance(value, float):
            value = int(value) if value == int(value) else round(value, 2)
        lines.append(f"  {push * 100:+3.0f} points  {settings['labels'].get(name, name)}: {value}")
    return "\n".join(lines)