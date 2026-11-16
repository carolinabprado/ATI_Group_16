"""Feature engineering: fixed formulas on ONE row at a time (nothing learned, no other rows),
so it is safe on train, test.csv and a single new purchase from the client interface."""
import numpy as np
import pandas as pd


def _ratio(a: pd.Series, b: pd.Series) -> pd.Series:
    """a / b, with NaN where b is 0 or missing (the imputer fills it later)."""
    return a / b.where(b != 0)


def add_features(df: pd.DataFrame, date_column: str = "purchase_date") -> pd.DataFrame:
    out = df.copy()
    date = pd.to_datetime(out[date_column])
    out["purchase_month"] = date.dt.month
    out["purchase_weekday"] = date.dt.dayofweek

    #how late is this purchase compared to the customer's usual rhythm (>1= later than usual)
    out["overdue_ratio"] = _ratio(out["days_since_previous_purchase"], out["prior_mean_gap_days"])
    #recent activity vs the last year (close to 1 = most of the year's activity is recent)
    out["spend_trend_90_365"] = _ratio(out["spend_90d"], out["spend_365d"])
    out["count_trend_90_365"] = _ratio(out["purchase_count_90d"], out["purchase_count_365d"])
    #this purchase vs the customer's average purchase
    out["value_vs_mean"] = _ratio(out["Total a Pagar"], out["prior_mean_purchase_value"])
    #margin and discount share of the current purchase
    out["margin_share"] = _ratio(out["Total a Pagar"] - out["Custo"], out["Total a Pagar"])
    out["discount_share"] = _ratio(out["Total Desc_ Global"] + out["Total Desc_ Linha"], out["Total a Pagar"])

    #from clientes.csv (after join_customers): years as a customer at purchase time
    if "customer_since_year" in out.columns:
        out["years_as_customer"] = date.dt.year - out["customer_since_year"]
    return out.replace([np.inf, -np.inf], np.nan)