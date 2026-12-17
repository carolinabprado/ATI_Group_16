"""
`python main.py train --task regression`

raw data -> clean (src/data.py) -> drop columns -> join clientes.csv -> engineered features
-> sort by date, lock the most recent rows as hold-out
-> keep only those samples that resulted in repeat purchases and have a current spending value(classification target = 1 and regression target != Nan )
-> time-ordered CV of the whole pipeline on the development rows (optionally tuned, nested CV)
-> (optional) one evaluation on the hold-out
-> refit on ALL training rows -> models/regressor.joblib
-> scoreboard row (reports/regression_runs.csv) + full report (reports/regression/)
"""
import os
import shutil
import tempfile
from datetime import datetime

import joblib
from src.train_classification import prepare_rows
from src.classification import  time_holdout_split
from src.regression import build_regression_pipeline, regression_rows,  split_features_target, make_cv
from src.data import drop_columns, join_customers, load_clean
from src.evaluate import build_scorers, cross_validate_pipeline, cv_report, oof_regression_report, flip_neg_scores, SHORT_NAMES
from src.features import add_features
from src.results import save_run, save_scores
from src.tuning import nested_cross_validate, tune_pipeline, tuning_report
from src.explain import explain_global, explain_rows


def train_regression(config: dict) -> None:

    task = 'regression'
    c = config["classification"]    #Some methods are reused and slightly modified from classification 
    r = config["regression"]
    run = datetime.now().strftime("%Y%m%d_%H%M%S")

    train, _, customers, _ = load_clean(config)
    train = prepare_rows(train, customers, config)
    dev, holdout = time_holdout_split(train, config["data"]["date_column"], config["cv"]["holdout_fraction"])
    dev = regression_rows(dev, config)          #keep only those samples that resulted in repeat purchases and have a current spending value
    X_dev, y_dev = split_features_target(dev, config)

    scorers = build_scorers(r["metrics"])
    metric = r["selection_metric"]
    short_metrics = [SHORT_NAMES.get(m,m) for m in r['metrics']]    #Short metrics names for the reports: "neg_root_mean_squared_error", "neg_mean_absolute_error" --> RMSE, MAE
    short_metric = SHORT_NAMES.get(metric,metric)
    cv = make_cv(r.get("cv", config["cv"]))
    cache = tempfile.mkdtemp(prefix="reg_cache_")          # fitted prep/selection reused between trials
    pipeline = build_regression_pipeline(config, memory=cache)
    tuning = r.get("tuning", {})
    report = []


    if tuning.get("enabled", False):
        inner_cv = make_cv({"n_splits": tuning["n_splits"], "gap_days": r['cv'].get("gap_days", 0)})
        search_space = tuning['search_spaces'][r['model']['type']]

        if r['model']['log_target']:
            search_space = {'regressor__'+ k: v for k,v in search_space.items()}

        fold_scores, oof = nested_cross_validate(pipeline, X_dev, y_dev, cv, inner_cv, scorers, metric,
                                                 search_space, tuning["n_trials"], config["seed"], task=task)
        fold_scores = flip_neg_scores(fold_scores, selection_metric = metric)         #flip negative to positive metrics

        pipeline, study = tune_pipeline(pipeline, X_dev, y_dev, inner_cv, scorers[metric],
                                        search_space, tuning["n_trials"], config["seed"])
        
        report += [cv_report(fold_scores, short_metrics, short_metric, "Nested CV (honest score of the tuning)"),
                   tuning_report(study, fold_scores, metric)]
    else:
        fold_scores, oof = cross_validate_pipeline(pipeline, X_dev, y_dev, cv, scorers, metric, task  = task)
        fold_scores = flip_neg_scores(fold_scores, selection_metric = metric) #flip negative to positive metrics values
        report.append(cv_report(fold_scores, short_metrics, short_metric, "Cross-validation, development rows"))
    report.append(oof_regression_report(y_dev, oof))

    row = {"run": run, "model": r["model"]["type"],
           "selection": r["feature_selection"]["method"] if r["feature_selection"].get("enabled") else "none",
           "tuned": tuning.get("enabled", False)}
    row.update({f"cv_{m}": fold_scores[m].mean() for m in short_metrics})
    row[f"cv_{short_metric}_std"] = fold_scores[short_metric].std()

    if r.get("evaluate_holdout", False):                    # ONCE, at the very end of the project
        holdout = regression_rows(holdout, config)
        X_hold, y_hold = split_features_target(holdout, config)
        final = pipeline.fit(X_dev, y_dev)
        hold = {m: s(final, X_hold, y_hold) for m, s in scorers.items()}
        hold = {m.removeprefix("neg_"): (-v if m.startswith("neg_") else v) for m, v in hold.items()} #flip negative to positive metrics
        row.update({f"holdout_{m}": hold[m] for m in hold.keys()})
        report.append("Hold-out (most recent rows, never used before):\n" +
                      "\n".join(f"{SHORT_NAMES[f'neg_{m}'] if m != 'r2' else m}: {hold[m]:.3f}" for m in hold.keys()))

    #Preparation of the final regression model
    train = regression_rows(train, config)
    X_all, y_all = split_features_target(train, config)

    memory_param = "regressor__memory" if r["model"]["log_target"] else "memory"    # Rename the 'memory' parameter, which belongs exclusively to the pipeline within the TransformedTargetRegressor
    pipeline.set_params(**{memory_param: None}).fit(X_all, y_all)                   #The cach folder was deleted; the saved model doesn't need it
    
    os.makedirs(config["paths"]["models"], exist_ok=True)
    model_path = os.path.join(config["paths"]["models"], "regressor.joblib")
    joblib.dump(pipeline, model_path)                                               #Save the fitted model
    shutil.rmtree(cache, ignore_errors=True)

    if (config.get("explain") or {}).get("enabled", False):
        print("\nExplaining the final model ...", flush=True)
        explain_dir = os.path.join(config["paths"]["figures"], f"explain_regression_{run}")
        explanations = explain_global(pipeline, X_dev, y_dev, cv, config, explain_dir, task=task)

        ids = dev[config["data"]["id_column"]]
        rows = X_dev[ids.isin(config["explain"].get("regression_ids") or []).to_numpy()]
        rows.index = ids[rows.index]
        explanations += explain_rows(pipeline, X_dev, rows, config, explain_dir, task=task)
        report.append(explanations)

    runs = save_scores(r["scoreboard"], row)
    path = save_run(r["reports_dir"], run, r, "\n\n".join(report))
    print("\n\n".join(report))
    print(f"Report saved to {path}\n")
    print(runs.tail(10).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    