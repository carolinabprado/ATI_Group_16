"""
`python main.py train --task classification`

raw data -> clean (src/data.py) -> drop columns -> join clientes.csv -> engineered features
-> sort by date, lock the most recent rows as hold-out
-> time-ordered CV of the whole pipeline on the development rows (optionally tuned, nested CV)
-> (optional) one evaluation on the hold-out
-> refit on ALL training rows -> models/classifier.joblib
-> scoreboard row (reports/classification_runs.csv) + full report (reports/classification/)
"""
import os
import shutil
import tempfile
from datetime import datetime

import joblib

from src.classification import build_pipeline, make_cv, split_features_target, time_holdout_split
from src.data import drop_columns, join_customers, load_clean
from src.evaluate import build_scorers, cross_validate_pipeline, cv_report, oof_classification_report
from src.features import add_features
from src.results import save_run, save_scores
from src.tuning import nested_cross_validate, tune_pipeline, tuning_report
from src.explain import explain_global, explain_rows

def prepare_rows(df, customers, config):
    """Same steps for train, test.csv and a client purchase (cleaning happens before)."""
    df = drop_columns(df, config) # remove useless columns (random_noise, addresses...)
    keep = [config["data"]["customer_column"]] + config["data"].get("customer_columns", []) # add 4 columns from clientes.csv
    df = join_customers(df, customers[keep], config["data"]["customer_column"]) # add engineered features
    return add_features(df, config["data"]["date_column"])


def train_classification(config: dict) -> None:
    c = config["classification"]
    run = datetime.now().strftime("%Y%m%d_%H%M%S")

    train, _, customers, _ = load_clean(config)
    train = prepare_rows(train, customers, config)
    dev, holdout = time_holdout_split(train, config["data"]["date_column"], config["cv"]["holdout_fraction"])
    X_dev, y_dev = split_features_target(dev, config)

    scorers = build_scorers(c["metrics"])
    metric = c["selection_metric"]
    cv = make_cv(config["cv"])
    cache = tempfile.mkdtemp(prefix="clf_cache_")          # fitted prep/selection reused between trials
    pipeline = build_pipeline(config, memory=cache)
    tuning = c.get("tuning", {})
    report = []

    if tuning.get("enabled", False):
        inner_cv = make_cv({**config["cv"], "n_splits": tuning["n_splits"]})
        fold_scores, oof = nested_cross_validate(pipeline, X_dev, y_dev, cv, inner_cv, scorers, metric,
                                                 tuning["search_space"], tuning["n_trials"], config["seed"])
        pipeline, study = tune_pipeline(pipeline, X_dev, y_dev, inner_cv, scorers[metric],
                                        tuning["search_space"], tuning["n_trials"], config["seed"])
        report += [cv_report(fold_scores, c["metrics"], metric, "Nested CV (honest score of the tuning)"),
                   tuning_report(study, fold_scores, metric)]
    else:
        fold_scores, oof = cross_validate_pipeline(pipeline, X_dev, y_dev, cv, scorers, metric)
        report.append(cv_report(fold_scores, c["metrics"], metric, "Cross-validation, development rows"))
    report.append(oof_classification_report(y_dev, oof, c["threshold"]))

    row = {"run": run, "model": c["model"]["type"],
           "selection": c["feature_selection"]["method"] if c["feature_selection"].get("enabled") else "none",
           "tuned": tuning.get("enabled", False)}
    row.update({f"cv_{m}": fold_scores[m].mean() for m in c["metrics"]})
    row[f"cv_{metric}_std"] = fold_scores[metric].std()

    if c.get("evaluate_holdout", False):                    # ONCE, at the very end of the project
        X_hold, y_hold = split_features_target(holdout, config)
        final = pipeline.fit(X_dev, y_dev)
        hold = {m: s(final, X_hold, y_hold) for m, s in scorers.items()}
        row.update({f"holdout_{m}": v for m, v in hold.items()})
        report.append("Hold-out (most recent rows, never used before):\n" +
                      "\n".join(f"  {m}: {v:.3f}" for m, v in hold.items()))

    X_all, y_all = split_features_target(train, config)
    pipeline.set_params(memory=None).fit(X_all, y_all)
    os.makedirs(config["paths"]["models"], exist_ok=True)
    model_path = os.path.join(config["paths"]["models"], "classifier.joblib")
    joblib.dump(pipeline, model_path)
    shutil.rmtree(cache, ignore_errors=True)

    if (config.get("explain") or {}).get("enabled", False):
        print("\nExplaining the final model ...", flush=True)
        explain_dir = os.path.join(config["paths"]["figures"], f"explain_{run}")
        explanations = explain_global(pipeline, X_dev, y_dev, cv, config, explain_dir)

        ids = dev[config["data"]["id_column"]]            # to find the example purchases by id
        rows = X_dev[ids.isin(config["explain"].get("classification_ids") or []).to_numpy()]
        rows.index = ids[rows.index]
        explanations += explain_rows(pipeline, X_dev, rows, config, explain_dir)
        report.append(explanations)

    runs = save_scores(c["scoreboard"], row)
    path = save_run(c["reports_dir"], run, c, "\n\n".join(report))
    print("\n\n".join(report))
    print(f"\nModel saved to {model_path}\nReport saved to {path}\n")
    print(runs.tail(10).to_string(index=False, float_format=lambda v: f"{v:.3f}"))

