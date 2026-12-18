"""Explanations as in class (week 13, 14_explanations): permutation importance and SHAP (global),
SHAP and LIME (per purchase)."""

import os

import matplotlib
matplotlib.use("Agg")                     # save the figures to files, without opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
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

def lime_explanations(pipeline, X_background, X_rows, preprocessing_config: dict, mode: str = "classification",
                      num_features: int = 5, random_state=None) -> list:
    """
    One LIME explanation per row of `X_rows` (class function): LIME samples fake purchases around the row
    (spread taken from `X_background`), asks the WHOLE pipeline for their prediction and fits a small
    weighted linear model with `num_features` rules. LIME cannot sample gaps, so they are filled first
    (median, or the most frequent category).
    Not in class: `mode="regression"` explains the predicted spend in EUR. The history columns are made
    inside the pipeline from customer and date, so those two stay fixed and LIME only varies the raw features.
    """
    columns = preprocessing_config["numeric_features"] + preprocessing_config["categorical_features"]
    categorical = preprocessing_config["categorical_features"]
    fixed = [c for c in X_rows.columns if c not in columns]
    # categories from the background AND the rows: a category may not be in the background
    categories = {c: list(pd.Categorical(pd.concat([X_background[c], X_rows[c]]).dropna()).categories)
                  for c in categorical}

    def encode(X):                                      # LIME needs numbers: categories become codes
        out = X[columns].copy()
        for c in categorical:
            out[c] = out[c].fillna(X_background[c].mode()[0]).map({v: i for i, v in enumerate(categories[c])})
        return out.fillna(X_background[columns].median(numeric_only=True)).to_numpy(dtype=float)

    def predict_for(row):
        def predict(codes):                             # codes back to categories, then the whole pipeline
            X = pd.DataFrame(codes, columns=columns)
            for c in categorical:
                X[c] = [categories[c][int(round(code))] for code in X[c]]
            for c in fixed:                             # customer, date...: the same for every fake purchase
                X[c] = row[c]
            X = X[list(X_rows.columns)]
            return pipeline.predict_proba(X) if mode == "classification" else pipeline.predict(X)
        return predict

    explainer = LimeTabularExplainer(
        encode(X_background), feature_names=columns, mode=mode,
        class_names=["no", "yes"] if mode == "classification" else None,
        categorical_features=[columns.index(c) for c in categorical],
        categorical_names={columns.index(c): categories[c] for c in categorical}, random_state=random_state)
    return [explainer.explain_instance(code, predict_for(X_rows.iloc[i]), num_features=num_features)
            for i, code in enumerate(encode(X_rows))]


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


def score_change(metric: str) -> str:
    """How a shuffled column hurts the score, in words. sklearn's error scores are negated (neg_...),
    so for them the score gets WORSE when the error goes UP."""
    return "increase in the RMSE (EUR)" if metric == "neg_root_mean_squared_error" else f"drop in {metric}"


def plot_rankings(table: pd.DataFrame, metric: str, path: str, unit: str = "the probability") -> None:
    """Saves the two global rankings side by side: permutation importance and mean |SHAP|."""
    table = table.iloc[::-1]
    fig, (left, right) = plt.subplots(1, 2, sharey=True, figsize=(11, 0.4 * len(table) + 1.6))
    left.barh(table.index, table["importance"].fillna(0), xerr=table["std"].fillna(0), color="#2a78d6")
    left.axvline(0, color="grey", linewidth=0.8)
    left.set_xlabel(f"{score_change(metric)} when the column is shuffled")
    left.set_title("Permutation importance: helps the model be right")
    right.barh(table.index, table["mean_abs_shap"].fillna(0), color="#eb6834")
    right.set_xlabel(f"mean |SHAP| (change in {unit})")
    right.set_title("SHAP: moves the predictions")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_person(row_id, prediction: float, base_value: float, contributions: pd.Series, values: pd.Series,
                lime, path: str, what: str = "probability", fmt: str = ".2f", max_features: int = 8) -> None:
    """
    Saves one purchase's SHAP contributions (red up, blue down) and LIME weights (green up, red down)
    side by side. `values` are the purchase's values, by feature, shown next to the SHAP names.
    """
    top = contributions.reindex(contributions.abs().sort_values(ascending=False).index)[:max_features][::-1]
    top.index = [f"{name} = {values[name]}" for name in top.index]
    rules = pd.Series(dict(lime.as_list()))[::-1]
    local = float(np.ravel(lime.local_pred)[0])
    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 0.45 * max(len(top), len(rules)) + 1.8))
    bars = left.barh(top.index, top.values, color=np.where(top.values > 0, "#d6336c", "#2a78d6"))
    left.bar_label(bars, labels=[f"{v:+{fmt}}" for v in top.values], padding=3)
    left.axvline(0, color="grey", linewidth=0.8)
    left.set_xlabel(f"contribution to the {what}")
    left.set_title(f"SHAP: average {base_value:{fmt}} -> this purchase {prediction:{fmt}}", fontsize=10)
    bars = right.barh(rules.index, rules.values, color=np.where(rules.values > 0, "#2f9e44", "#e03131"))
    right.bar_label(bars, labels=[f"{v:+{fmt}}" for v in rules.values], padding=3)
    right.axvline(0, color="grey", linewidth=0.8)
    right.set_xlabel("weight in LIME's local linear model")
    right.set_title(f"LIME: local model {local:{fmt}}, fidelity R2 {lime.score:.2f}", fontsize=9, loc="right")
    for ax in (left, right):
        ax.margins(x=0.3)
    fig.suptitle(f"Purchase {row_id}: {what} {prediction:{fmt}}", fontweight="bold")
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
    ax.set_xlabel(f"{score_change(metric)} when the column is shuffled")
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
            f"Permutation importance: {score_change(metric)} on the validation rows of each fold.\n"
            f"mean |SHAP|: average change in {unit}, on {len(sample)} development rows.\n"
            + table.to_string(float_format=lambda v: f"{v:.4f}", na_rep="")
            + f"\nPlots: {out_dir}\n")


def explain_rows(pipeline, X, rows: pd.DataFrame, config: dict, out_dir: str,
                 task: str = "classification") -> str:
    """
    Explains each row of `rows` (its index names the files) with a SHAP waterfall, a LIME plot and both
    side by side, saved to `out_dir`, and returns a report with both explanations. `X` gives the
    background: what "an average purchase" looks like.
    """
    if rows.empty:
        return ""
    explain_config = config["explain"]
    seed = explain_config.get("random_state")
    categorical = config[task]["preprocessing"]["categorical_features"]
    os.makedirs(out_dir, exist_ok=True)

    explanation = shap_explanation(pipeline, rows, X, explain_config.get("n_background", 100), seed, task)
    explanation = group_by_variable(explanation, pipeline, rows, categorical)
    limes = lime_explanations(pipeline, X, rows, config[task]["preprocessing"], task,
                              explain_config.get("lime_num_features", 5), seed)
    if task == "classification":
        predictions, what, fmt = pipeline.predict_proba(rows)[:, 1], "probability", ".3f"
    else:                                   # the expected spend, in EUR
        predictions, what, fmt = pipeline.predict(rows), "expected spend (EUR)", ",.0f"

    report = f"\nLocal explanations ({what})\n"
    for i, (row_id, lime) in enumerate(zip(rows.index, limes)):
        person = explanation[i]
        shap.plots.waterfall(person, max_display=10, show=False)
        plt.gcf().suptitle(f"SHAP: purchase {row_id}, {what} {predictions[i]:{fmt}}", y=1.02)
        plt.savefig(os.path.join(out_dir, f"shap_waterfall_{row_id}.png"), dpi=150, bbox_inches="tight")
        plt.close("all")

        lime.as_pyplot_figure()
        plt.gcf().suptitle(f"LIME: purchase {row_id}, {what} {predictions[i]:{fmt}}")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"lime_{row_id}.png"), dpi=150)
        plt.close("all")

        contributions = pd.Series(explanation.values[i], index=explanation.feature_names)
        plot_person(row_id, predictions[i], explanation.base_values[i], contributions,
                    pd.Series(person.data, index=person.feature_names), lime,
                    os.path.join(out_dir, f"person_{row_id}.png"), what, ".2f" if task == "classification" else ",.0f")
        top = contributions.reindex(contributions.abs().sort_values(ascending=False).index)[:5]
        report += (f"\nPurchase {row_id}: {what} {predictions[i]:{fmt}}\n"
                   f"  SHAP (base {explanation.base_values[i]:{fmt}} + contributions = {what}):\n"
                   + "".join(f"    {name:<30s} {value:+{fmt}}\n" for name, value in top.items())
                   + f"  LIME (local linear model {float(np.ravel(lime.local_pred)[0]):{fmt}}, fidelity R2 {lime.score:.2f}):\n"
                   + "".join(f"    {rule:<44s} {weight:+{fmt}}\n" for rule, weight in lime.as_list()))
    return report + f"\nPlots: {out_dir} (person_<id>.png: SHAP and LIME side by side)\n"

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