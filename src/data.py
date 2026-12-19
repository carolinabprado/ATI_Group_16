"""Load train/test/clientes, clean them, join."""
import os

import pandas as pd

from src.cleaning import clean_customers, clean_dataset, drop_duplicate_rows, drop_empty_rows
from src.features import add_features


def load_raw(config: dict):
    """Returns (train, test, customers) exactly as in the CSV files."""
    d = config["data"]
    return pd.read_csv(d["train"]), pd.read_csv(d["test"]), pd.read_csv(d["customers"])


def join_customers(df: pd.DataFrame, customers: pd.DataFrame, customer_column: str = "customer_id") -> pd.DataFrame:
    """Left join on customer_id. Never changes the number of rows."""
    out = df.merge(customers, on=customer_column, how="left", validate="many_to_one")
    assert len(out) == len(df), "join changed the number of rows"
    return out


def load_clean(config: dict):
    """Raw files -> (train, test, customers, report).

    Train loses its empty rows and duplicates; test keeps every row (one Kaggle
    prediction per ID). Nothing here uses the targets or other test rows."""
    train, test, customers = load_raw(config)
    cfg = config["cleaning"]

    train, n_empty = drop_empty_rows(train, cfg["empty_row_marker"])
    train, report_tr = clean_dataset(train, config)
    train, n_dup = drop_duplicate_rows(train, cfg["duplicate_ignore_columns"])
    test, report_te = clean_dataset(test, config)

    report = pd.concat([report_tr.assign(dataset="train"), report_te.assign(dataset="test")], ignore_index=True)
    structural = pd.DataFrame([
        {"step": "empty row dropped (train only)", "column": cfg["empty_row_marker"], "rows": n_empty, "dataset": "train"},
        {"step": "duplicate row dropped (train only)", "column": "-", "rows": n_dup, "dataset": "train"},
    ])
    report = pd.concat([structural, report], ignore_index=True)[["dataset", "step", "column", "rows"]]
    return train.reset_index(drop=True), test.reset_index(drop=True), clean_customers(customers), report


def save_clean(config: dict) -> None:
    """`python main.py clean`: writes the cleaned train, test and clientes files and the cleaning report.
    For consultation only: train, predict, client and dashboard clean the raw files in memory every time
    (`load_clean`) and never read these files. The columns are those of the raw files, before the column
    drop, the join with clientes.csv and the engineered features."""
    train, test, customers, report = load_clean(config)
    folder = config["data"]["processed"]
    os.makedirs(folder, exist_ok=True)
    for name, df in [("train_clean.csv", train), ("test_clean.csv", test), ("clientes_clean.csv", customers)]:
        path = os.path.join(folder, name)
        df.to_csv(path, index=False, lineterminator="\n")
        print(f"{len(df):>5} rows -> {path}")
    path = config["data"]["cleaning_report"]
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    report.to_csv(path, index=False, lineterminator="\n")
    print(f"{len(report):>5} steps -> {path}")


def drop_columns(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Feature-selection step, applied AFTER cleaning (cleaning needs these columns for its identities).
    Same list for train, validation, test and client input."""
    return df.drop(columns=[c for c in config["data"].get("drop_columns", []) if c in df.columns])


def prepare_rows(df: pd.DataFrame, customers: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Same steps for train, test.csv and a client purchase (cleaning happens before):
    drop the columns we do not use, join clientes.csv, add the engineered features."""
    df = drop_columns(df, config)
    keep = [config["data"]["customer_column"]] + config["data"].get("customer_columns", [])
    df = join_customers(df, customers[keep], config["data"]["customer_column"])
    return add_features(df, config["data"]["date_column"])
