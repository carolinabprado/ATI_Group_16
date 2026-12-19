# ETAI 2026/27 - Group 16: "Everything & Then Some"

For each purchase, the pipeline predicts whether the customer buys again within 90 days (classification) and, for the customers predicted to return, how much they will spend in those 90 days (regression).

**Team:** Carolina Braun Prado, Carolina dos Reis Raposo, Luís Miguel Estevinha, Conrad Hugo Kadel

## Results

| | Model | Cross-validation (nested, time-ordered) | Hold-out (most recent 20% of train) | Kaggle |
|---|---|---|---|---|
| Classification | XGBoost, tuned with Optuna, threshold 0.5 | ROC-AUC 0.789 ± 0.018, F1 0.745, precision 0.722, recall 0.771 | ROC-AUC 0.807, F1 0.762, precision 0.783, recall 0.741 | public F1 **0.81025** |
| Regression | XGBoost, tuned with Optuna | RMSE 1893.9 ± 225.8, MAE 1239.7, R² 0.444 | RMSE 2377.7, MAE 1247.3, R² 0.471 | - |

- We select and tune by ROC-AUC, which does not depend on the threshold, and report F1, precision and recall at the decision threshold because the Kaggle metric is F1.
- Predicting "will return" for **every** purchase already gives an F1 of 0.711, so ROC-AUC (0.789 against 0.5 for no information) is the fairer measure of what the classifier learned.
- The regression is trained on purchases that returned (mean spend 1,922 EUR). Its MAE is 29% below predicting the mean (1,240 against 1,750 EUR), but still large: use the expected spend to rank customers, not as an exact forecast.
- The classification hold-out was read twice (threshold 0.4 and 0.5, see "Decision threshold"); the regression hold-out once.

## Repository structure

```
.
├── main.py                     # entry point: clean, train, predict, client, dashboard
├── config.yaml                 # all tunable settings live here
├── requirements.txt
├── README.md                   # this file
├── src/
│   ├── data.py                 # loading, cleaning, joining clientes.csv
│   ├── cleaning.py             # empty rows, duplicates, invalid values
│   ├── features.py             # engineered features + customer history (no leakage)
│   ├── classification.py       # classification pipeline: preprocessing, selection, models, CV
│   ├── regression.py           # regression pipeline for predicted returners
│   ├── tuning.py               # Optuna tuning + nested cross-validation
│   ├── evaluate.py             # time-ordered CV, metrics at the decision threshold
│   ├── train_classification.py # train --task classification
│   ├── train_regression.py     # train --task regression
│   ├── predict.py              # batch prediction and client interface
│   ├── explain.py              # permutation importance, SHAP and LIME
│   ├── dashboard.py            # static HTML dashboard
│   └── results.py              # saves each run's report and scoreboard row
├── notebooks/
│   ├── 01_eda_cleaning.ipynb   # exploration and cleaning decisions
│   └── 02_explainability.ipynb # global and individual explanations (permutation, SHAP, LIME)
├── examples/                   # new_customer.json, returning_customer.json (for `client`)
├── data/raw/                   # train.csv, test.csv, clientes.csv, sample_submission.csv
├── data/processed/             # cleaned train, test and clientes (created by clean)
├── models/                     # saved models (created by `train`, not tracked in git)
├── outputs/
│   ├── submissions/            # submission.csv, regression_predictions.csv (created by `predict`)
│   ├── figures/                # SHAP, LIME and permutation plots (created by `train`)
│   └── dashboard/              # dashboard.html (created by `dashboard`)
└── reports/
    ├── classification_runs.csv # scoreboard: one row per run
    ├── regression_runs.csv
    ├── cleaning_report.csv     # what the cleaning changed (created by `clean`)
    ├── classification/         # one full report per run
    └── regression/
```

## Setup

Requires **Python 3.12 or 3.13** (both tested). Python 3.14 and later were not tested, and 3.11 or older does not work (numpy 2.5). Tested on Windows 11 (Python 3.12.6 and 3.13) and macOS 26.6.2 (Python 3.12.8).

**Mac / Linux**
```bash
brew install libomp    # Mac only, needed by XGBoost
python3 -m venv venv   # Python 3.12 or 3.13
source venv/bin/activate
pip install -r requirements.txt
```

**Windows (PowerShell)**
```powershell
py -3.12 -m venv venv   # or py -3.13
venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell blocks the activation script, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first (it only affects that window), or activate with `venv\Scripts\activate.bat` in `cmd`.

## How to run

```bash
python main.py clean                          # raw data -> data/processed/ (optional, for consultation)
python main.py train --task classification    # raw data -> models/
python main.py train --task regression
python main.py predict                        # writes outputs/submissions/
python main.py client --input examples/new_customer.json        # a first-time customer
python main.py client --input examples/returning_customer.json  # a returning customer
python main.py dashboard                      # outputs/dashboard/dashboard.html (needs both models trained)
```

(On Windows use the same commands; `python3` may be `python`.)

- `predict` writes `outputs/submissions/submission.csv` (`ID`, `repeat_purchase_90d`) and `outputs/submissions/regression_predictions.csv` (the expected spend of the purchases predicted to return).
- Every choice (model, threshold, search spaces, feature groups) is in `config.yaml`; no code needs to change. The seed is fixed: a fresh clone on Windows reproduced the numbers here exactly. On macOS the tuning (Optuna and XGBoost) lands on slightly different settings, so a fresh run gives close but not identical results (classification ROC-AUC 0.786 against 0.789, regression RMSE 1,916 against 1,894, and 35 of the 986 classification labels change); the files in `outputs/submissions/` are the ones from the final run that was submitted to Kaggle.
- Each `train` adds a row to `reports/*_runs.csv` and a report to `reports/`. Yellow warnings during `train` are expected and harmless: the earliest purchases (July 2015) have no customer history yet, so a few history columns are empty in the first small tuning folds, and the iterative imputer reaches its iteration limit.

## Data exploration and cleaning

`notebooks/01_eda_cleaning.ipynb` documents every finding and decision (verdict table in section 14). The rules live in `config.yaml` (`cleaning:`) and are applied by `src/cleaning.py`: 

- 65 empty train rows are dropped (train only; test rows are never dropped): 6,469 train and 986 test purchases remain.
- 1e9 placeholders, sign flips, inflated values and impossible `-4` day gaps are repaired with exact identities between columns, or set to NaN when none exists.
- Columns we do not model on are listed in `data.drop_columns`; `customer_type` in `clientes.csv` is empty and dropped.

`python main.py clean` writes the cleaned files to `data/processed/`; the pipeline itself cleans the raw files in memory every time.

## Method

- **Features** (`src/features.py`): the data's purchase and activity columns, the customer attributes from `clientes.csv`, 12 fixed-formula features (ratios, margin and discount shares, purchase rhythm, month, weekday) and three `CustomerHistory` features of the customer's own past outcomes. A past purchase counts only once its 90-day outcome was known at the row's date, for training, test and client rows alike, so no row sees its own target.
- **Pipeline:** scaling and iterative imputation for numeric columns, one-hot encoding for categorical ones, then the model, all fitted inside each fold.
- **Validation:** time-ordered folds (5 for classification, 4 for regression) with a 90-day gap, because the target looks 90 days ahead. The most recent 20% of the training purchases (2023-06 to 2025-02) are the hold-out; the test file (2025-05 to 2026-10) is later than all training data. Tuning (30 Optuna trials) is scored with a nested cross-validation.
- **Regression design:** trained on the purchases that returned and have a known spend (3,425 rows) and applied only to the purchases predicted to return. Both tasks share the same cleaning, features, preprocessing and validation scheme, so the two answers are coherent: the regression answers "if it returns, how much".
- **One row at a time:** a test or client purchase is predicted from that row, the training data and `clientes.csv` only; predicting the whole file, a subset or one row gives identical results.

## Classification

Cross-validation on the development rows. The comparison uses ROC-AUC, the selection metric, because it does not depend on the decision threshold.

| Model | ROC-AUC |
|---|---|
| Dummy (always "returns") | 0.500 |
| Decision tree | 0.700 |
| Naive Bayes | 0.714 |
| Logistic regression | 0.752 |
| Gradient boosting | 0.747 |
| Hist gradient boosting | 0.763 |
| AdaBoost | 0.773 |
| XGBoost (default) | 0.743 |
| Random forest | 0.784 |
| AdaBoost, tuned (nested CV) | 0.777 |
| Random forest, tuned (nested CV) | 0.788 |
| **XGBoost, tuned (nested CV)** | **0.789** |

Tuned XGBoost and random forest are practically tied; we keep XGBoost. Gradient boosting and hist gradient boosting were compared untuned. Ablations with the tuned parameters fixed (ROC-AUC): reference 0.787; no customer-history features 0.786; feature selection `from_model` 0.782 and `vote` 0.783; median imputer 0.787; KNN imputer 0.786; robust scaler 0.787; ordinal encoder 0.785. None helps, so **feature selection is implemented but off**. All runs are in `reports/classification_runs.csv`.

**Decision threshold.** We compared 0.4 and 0.5 with the same model:

| Threshold | CV F1 | CV precision / recall | Hold-out F1 | Kaggle public F1 |
|---|---|---|---|---|
| 0.4 | 0.752 | 0.663 / 0.870 | 0.788 | 0.80568 |
| 0.5 | 0.745 | 0.722 / 0.771 | 0.762 | 0.81025 |

The cross-validation and Kaggle differences are within noise (the public leaderboard moves about ±0.015); the hold-out, the most recent period, favours 0.4. We chose 0.5 because it is more balanced (balanced accuracy 0.715 against 0.682 on the hold-out) and flags 68.5% of the test purchases as returners instead of 80.6%. The group fixed 0.5 before the hold-out was read at that threshold.

## Regression

Nested cross-validation, tuned models:

| Model | RMSE | MAE | R² |
|---|---|---|---|
| Dummy (mean) | 2582 | 1750 | -0.015 |
| Decision tree | 2120 | 1396 | 0.293 |
| Random forest | 1952 | 1264 | 0.417 |
| Gradient boosting | 1931 | 1259 | 0.423 |
| Hist gradient boosting | 1916 | 1248 | 0.434 |
| **XGBoost** | **1894** | **1240** | **0.444** |

Also tested (`reports/regression_runs.csv`): feature selection `from_model` (RMSE 1900), no customer-history features (1929) and a log1p target (2168, much worse, so the target stays in euros).

## Explainability

SHAP and permutation importance (global) and SHAP and LIME (individual) for both models, run by `train`; figures in `outputs/figures/explain_<run>/`. `notebooks/02_explainability.ipynb` repeats them with the final models and adds three test purchases per model, with the results saved inside. The dashboard shows SHAP for every test purchase.

- **Classification:** the strongest signals are the customer's purchase count and spend in the last 365 days, then spend in the last 90 days, the customer's past repeat rate, line discounts and the month. Island, country and salesperson hardly matter. Purchase 10001650 is predicted at 0.89, mostly by its 365-day count and spend; purchase 10004971 at 0.18, because the customer bought at most once in the last year and usually waits long between purchases.
- **Regression:** `spend_365d` dominates (about 460 EUR of average change in the prediction), far ahead of `purchase_month`, `spend_90d` and `purchase_count_180d`. In this model `hist_repeat_rate` holds the customer's average spend in past purchases, and it is the second variable for SHAP (about 260 EUR).
- **Agreement:** permutation importance and SHAP agree on the top variables and differ on the weaker ones. The LIME fidelity (R²) is 0.68 for purchase 10001650 but 0.17 for purchase 10004971, so for that purchase its rules are only indicative.

**Business meaning.** A customer who bought several times and spent a lot in the last 12 months is the one who returns and spends again. The two answers let the commercial team act: customers with a low return probability are candidates for an incentive to come back, and those with a high expected spend are the ones to prioritise for retention and dedicated account management. The predictions describe past behaviour, not the effect of an action.

## Additional objectives

- **Dashboard for the commercial team** (`python main.py dashboard`, `src/dashboard.py`): predictions, SHAP for every test purchase, global SHAP images and LIME explanations in one file.
- **Ablation study** of the customer-history features, feature selection, imputer, scaler, encoder and the log target (tables above; every run in `reports/*_runs.csv`).
- **Threshold study**: 0.4 against 0.5 on cross-validation, hold-out and Kaggle (see "Decision threshold").
- **Stability over time**: the five time-ordered folds of the classification score a ROC-AUC between 0.763 and 0.809 (mean 0.789 ± 0.018); fold by fold in each report.

## Deployment

Training, batch prediction and the client run from the terminal with the commands in "How to run". The client (`python main.py client --input <file>.json`) takes one purchase and prints the return probability, the decision, the main reasons and, if it is predicted to return, the expected spend. It works for new customers (not in `clientes.csv`) and returning ones; the required fields are in `config.yaml` (`client:`), and the missing ones are estimated and counted in the output.

