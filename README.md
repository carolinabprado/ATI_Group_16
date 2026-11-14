# ETAI 2026/27 — Group XX: "Everything & Then Some"

Predicts, for each purchase, whether the customer buys again within 90 days
(classification) and how much they will spend in that period (regression).

**Team:** Name 1 · Name 2 · Name 3 · Name 4

## Repository structure

```
data/raw/        train.csv, test.csv, clientes.csv, sample_submission.csv
notebooks/       exploration and decision notebooks (EDA, model comparison, XAI)
src/             pipeline code (data, cleaning, features, models, evaluation, explainability)
models/          saved models (created by `train`)
outputs/         Kaggle submission, regression predictions, figures
reports/         results and notes
config.yaml      every configurable choice (paths, seed, models, hyperparameters)
main.py          command-line entry point
```

## Setup

**Mac / Linux**
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

**Windows (PowerShell)**
```powershell
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## How to run

```bash
python main.py train --task classification   # raw data -> models/
python main.py train --task regression
python main.py predict                        # writes outputs/submissions/
python main.py client --input new_purchase.json
```

(On Windows use the same commands; `python3` may be `python`.)

## Data exploration and cleaning

`notebooks/01_eda_cleaning.ipynb` documents every finding and decision (verdict table in section 14).
The rules live in `config.yaml` (`cleaning:`) and are applied by `src/cleaning.py`:

- 65 empty train rows are dropped (train only; test rows are never dropped).
- 1e9 placeholders, sign flips, inflated values and impossible `-4` day gaps are repaired with exact identities between columns, or set to NaN when no identity exists.
- Columns we do not model on are listed in `data.drop_columns` in `config.yaml` and removed by `src.data.drop_columns` after cleaning. `customer_type` in `clientes.csv` is empty and dropped.

## Results

| Task | Model | CV score | Kaggle / test |
|---|---|---|---|
| Classification | | | |
| Regression | | | |
