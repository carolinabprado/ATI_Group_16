"""
Cleaning: empty rows, duplicates, invalid values, impossible combinations.

Every rule here was found in notebooks/01_eda_cleaning.ipynb and is driven by the
`cleaning:` block of config.yaml. Same design as the week 3/4 pipeline:

  - `clean_dataset` is ROW-PRESERVING and TARGET-FREE. It only looks at one row at a time
    (never at other rows, never at the targets), so it is safe on test.csv and on a single
    new purchase from the client interface (brief, final note 1).
  - `drop_empty_rows` and `drop_duplicate_rows` are TRAINING-ONLY: every test row needs a prediction.
  - Where an exact identity exists between columns, the bad value is REPAIRED; otherwise it
    becomes NaN and the imputer in the model pipeline decides.
"""
import numpy as np
import pandas as pd

TOL = 0.01  # euro / day tolerance for the identity checks


# --------------------------------------------------------------------------- train-only
def drop_empty_rows(df: pd.DataFrame, marker_column: str):
    """TRAINING ONLY. Drops rows where the whole feature block is missing (only ID,
    customer_id and the targets survived). Returns (df, number_dropped)."""
    keep = df[marker_column].notna()
    return df[keep].copy(), int((~keep).sum())


def drop_duplicate_rows(df: pd.DataFrame, ignore_columns: list):
    """TRAINING ONLY. Drops rows identical in every column except `ignore_columns`
    (the row ID and the random noise, which differ by construction)."""
    subset = [c for c in df.columns if c not in ignore_columns]
    keep = ~df.duplicated(subset=subset, keep="first")
    return df[keep].copy(), int((~keep).sum())


# --------------------------------------------------------------------------- row-level
def flag_invalid_values(df: pd.DataFrame, rules: dict) -> pd.DataFrame:
    """{column: {"min": .., "max": ..}} -> violations become NaN in place.
    Returns a report with the number of violations per column."""
    rows = []
    for column, bounds in rules.items():
        if column not in df.columns:
            continue
        x = pd.to_numeric(df[column], errors="coerce")
        low = x >= bounds["min"] if "min" in bounds else pd.Series(True, index=x.index)
        high = x <= bounds["max"] if "max" in bounds else pd.Series(True, index=x.index)
        bad = x.notna() & ~(low & high)
        df.loc[bad, column] = np.nan
        rows.append({"step": "invalid value -> NaN", "column": column, "rows": int(bad.sum())})
    return pd.DataFrame(rows, columns=["step", "column", "rows"])


def clean_dataset(df: pd.DataFrame, config: dict):
    """Returns (clean_df, report). Row-preserving, no target needed."""
    cfg = config["cleaning"]
    c = cfg["columns"]
    out = df.copy()
    log = []

    def note(step, column, mask):
        log.append({"step": step, "column": column, "rows": int(mask.sum())})

    # 0. types and text hygiene
    out[config["data"]["date_column"]] = pd.to_datetime(out[config["data"]["date_column"]])
    for col in out.select_dtypes(include="object").columns:
        out[col] = out[col].astype("string").str.strip().replace("", pd.NA).astype(object)
        out[col] = out[col].where(out[col].notna(), np.nan)

    # 1. sign flips: a negative amount whose absolute value is consistent -> abs()
    for col in cfg["sign_flip_columns"]:
        neg = out[col] < 0
        out.loc[neg, col] = -out.loc[neg, col]
        note("sign flip -> abs()", col, neg)

    # 2. domain rules (negatives, 1e9 placeholders, -4 days ...) -> NaN
    log.extend(flag_invalid_values(out, cfg["validity_rules"]).to_dict("records"))

    # 3. impossible combinations -> NaN (cannot be repaired)
    bad = out[c["spend_365"]] > out[c["total"]] + TOL
    out.loc[bad, c["spend_365"]] = np.nan
    note("spend_365d > prior_total_spend -> NaN", c["spend_365"], bad)
    bad = out[c["spend_365"]] < out[c["spend_180"]] - TOL
    out.loc[bad, c["spend_365"]] = np.nan
    note("spend_365d < spend_180d -> NaN", c["spend_365"], bad)
    bad = out[c["max"]] > out[c["total"]] + TOL
    out.loc[bad, c["max"]] = np.nan
    note("prior_max > prior_total_spend -> NaN", c["max"], bad)

    # 4. repair with exact identities (hold on 99-100 % of the valid rows; the exceptions are corrupt values)
    cnt = out[c["count"]]
    # 4a. mean purchase value = total / count
    mean = (out[c["total"]] / cnt.where(cnt > 0)).where(cnt > 0)
    changed = (out[c["mean"]].isna() | ((out[c["mean"]] - mean).abs() > 0.5)) & mean.notna()
    out[c["mean"]] = mean
    note("recomputed = total / count", c["mean"], changed)

    # 4b. tenure = days_since_last + mean_gap * (count - 1)
    ten, dsp, gap = out[c["tenure"]], out[c["days_since_last"]], out[c["mean_gap"]]
    fill = dsp.isna() & (cnt == 1)
    out.loc[fill, c["days_since_last"]] = ten[fill]
    note("recomputed (1 prior purchase: = tenure)", c["days_since_last"], fill)
    dsp = out[c["days_since_last"]]
    fill = dsp.isna() & (cnt >= 2) & gap.notna()
    out.loc[fill, c["days_since_last"]] = (ten - gap * (cnt - 1)).round()[fill]
    note("recomputed = tenure - gap*(count-1)", c["days_since_last"], fill)
    dsp = out[c["days_since_last"]]
    fill = gap.isna() & (cnt >= 2) & dsp.notna()
    out.loc[fill, c["mean_gap"]] = ((ten - dsp) / (cnt - 1))[fill]
    note("recomputed = (tenure - days_since_last)/(count-1)", c["mean_gap"], fill)

    # 4c. spend_365d from the other windows (exact when the purchase counts coincide)
    s = out[c["spend_365"]]
    c365, c180 = out[c["count_365"]], out[c["count_180"]]
    for step, cond, value in [
        ("recomputed = 0 (no purchase in 365d)", c365 == 0, 0.0),
        ("recomputed = prior_total_spend (all purchases in 365d)", (c365 == cnt) & out[c["total"]].notna(), out[c["total"]]),
        ("recomputed = spend_180d (same purchases as 180d)", (c365 == c180) & out[c["spend_180"]].notna(), out[c["spend_180"]]),
    ]:
        new = value if isinstance(value, pd.Series) else pd.Series(value, index=out.index)
        changed = cond & (s.isna() | ((s - new).abs() > TOL))
        out.loc[cond, c["spend_365"]] = new[cond]
        s = out[c["spend_365"]]
        note(step, c["spend_365"], changed)

    report = pd.DataFrame(log, columns=["step", "column", "rows"])
    return out, report[report["rows"] > 0].reset_index(drop=True)


def clean_customers(customers: pd.DataFrame) -> pd.DataFrame:
    """clientes.csv: drop columns that are 100 % empty, one row per customer_id."""
    out = customers.dropna(axis=1, how="all").copy()
    for col in out.select_dtypes(include="object").columns:
        out[col] = out[col].str.strip()
    return out.drop_duplicates(subset="customer_id", keep="first").reset_index(drop=True)
