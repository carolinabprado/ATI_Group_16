"""LIME (local explanations), as in class: LimeTabularExplainer on the WHOLE fitted pipeline.

Numeric columns are cut into quartile bins, so explanations read as rules ("purchase_count_365d > 7").
LIME cannot sample gaps, so they are filled first (median, most frequent category).
Used by notebooks/02_lime_explainability.ipynb and by `python main.py dashboard`."""
import pandas as pd
from lime.lime_tabular import LimeTabularExplainer


def lime_explanations(pipeline, X_background, X_rows, preprocessing_config, mode,
                      num_features=5, random_state=None):
    """One lime Explanation per row of X_rows.
    mode: "classification" (explains the probability of returning) or "regression" (explains the spend in EUR).
    Only the columns the model uses are perturbed; customer_id, purchase_date... stay fixed for each row."""
    columns = preprocessing_config["numeric_features"] + preprocessing_config["categorical_features"]
    categorical = preprocessing_config["categorical_features"]
    fixed = [c for c in X_rows.columns if c not in columns]
    # categories from the background AND the rows: a category may not be in the background
    categories = {c: list(pd.Categorical(pd.concat([X_background[c], X_rows[c]]).dropna()).categories)
                  for c in categorical}

    def encode(X):                                       # LIME needs numbers: categories become codes
        out = X[columns].copy()
        for c in categorical:
            out[c] = out[c].fillna(X_background[c].mode()[0]).map({v: i for i, v in enumerate(categories[c])})
        return out.fillna(X_background[columns].median(numeric_only=True)).to_numpy(dtype=float)

    def predict_fn_for(row):
        def predict(arr):                                # codes back to categories, then the whole pipeline
            X = pd.DataFrame(arr, columns=columns)
            for c in categorical:
                X[c] = [categories[c][int(round(code))] for code in X[c]]
            for c in fixed:
                X[c] = row[c]
            X = X[list(X_rows.columns)]
            return pipeline.predict_proba(X) if mode == "classification" else pipeline.predict(X)
        return predict

    explainer = LimeTabularExplainer(
        encode(X_background), feature_names=columns, mode=mode,
        class_names=["no", "yes"] if mode == "classification" else None,
        categorical_features=[columns.index(c) for c in categorical],
        categorical_names={columns.index(c): categories[c] for c in categorical}, random_state=random_state)
    return [explainer.explain_instance(row_encoded, predict_fn_for(X_rows.iloc[i]), num_features=num_features)
            for i, row_encoded in enumerate(encode(X_rows))]
