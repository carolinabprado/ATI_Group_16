"""Feature engineering: fixed formulas on ONE row at a time (nothing learned, no other rows),
so it is safe on train, test.csv and a single new purchase from the client interface."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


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
    
    # purchase rhythm: how regular the customer is, and how often they buy per 90 days
    out["gap_cv"] = _ratio(out["prior_std_gap_days"], out["prior_mean_gap_days"])
    out["gap_z90"] = _ratio(90 - out["prior_mean_gap_days"], out["prior_std_gap_days"])
    out["purchases_per_90d_life"] = _ratio(out["prior_purchase_count"] * 90, out["customer_tenure_days"])

    #from clientes.csv (after join_customers): years as a customer at purchase time
    if "customer_since_year" in out.columns:
        out["years_as_customer"] = date.dt.year - out["customer_since_year"]
    return out.replace([np.inf, -np.inf], np.nan)


class CustomerHistory(BaseEstimator, TransformerMixin):
    """
    The customer's OWN past repeat behaviour, learned from the training rows (a time-aware
    target encoding of customer_id). Brief, final note 1: a test row may use the training data,
    so for every row we look up that customer's earlier TRAINING purchases.

    No leakage: an earlier purchase counts only if its 90-day outcome was already known at the
    row's date (earlier_date + 90 days <= row_date). This rule is the same for training rows
    (so a row never sees its own target) and for test / client rows.

    Adds:
      hist_known_purchases  how many earlier purchases with a known outcome
      hist_repeat_rate      share of them followed by a repeat, shrunk towards the overall rate
                            (`smoothing` = how many "average" purchases are mixed in); new
                            customers get the overall rate
      hist_last_outcome     outcome of the most recent known purchase (NaN if none)
    """

    FEATURES = ["hist_known_purchases", "hist_repeat_rate", "hist_last_outcome"]

    def __init__(self, customer_col="customer_id", date_col="purchase_date", horizon_days=90, smoothing=5):
        self.customer_col = customer_col
        self.date_col = date_col
        self.horizon_days = horizon_days
        self.smoothing = smoothing

    def fit(self, X, y):
        known = pd.to_datetime(X[self.date_col]).values + np.timedelta64(self.horizon_days, "D")
        history = pd.DataFrame({"customer": X[self.customer_col].values, "known": known,
                                "y": np.asarray(y, dtype=float)})
        self.overall_rate_ = float(history["y"].mean())
        self.by_customer_ = {c: g.sort_values("known") for c, g in history.groupby("customer")}
        return self

    def transform(self, X):
        out = X.copy()
        dates = pd.to_datetime(X[self.date_col]).values
        n = np.zeros(len(X))
        rate = np.full(len(X), self.overall_rate_)
        last = np.full(len(X), np.nan)
        for i, (customer, date) in enumerate(zip(X[self.customer_col].values, dates)):
            past = self.by_customer_.get(customer)
            if past is None:
                continue                                    # new customer: overall rate, no last outcome
            k = np.searchsorted(past["known"].values, date, side="right")   # outcomes known by `date`
            if k == 0:
                continue
            ys = past["y"].values[:k]
            n[i], last[i] = k, ys[-1]
            rate[i] = (ys.sum() + self.smoothing * self.overall_rate_) / (k + self.smoothing)
        out["hist_known_purchases"] = n
        out["hist_repeat_rate"] = rate
        out["hist_last_outcome"] = last
        return out


class RepeatHistory(CustomerHistory):
    """CustomerHistory for the SPEND model. That model is trained on returners only, so the repeat
    flag is 1 on every training row and a history fitted on them would be constant (rate 1.0).
    Instead it is built from `reference`: (customer, date, flag) of ALL purchases of the fitting
    data, returners and non-returners. `fit` ignores y.

    No leakage: the lookup rule is the parent's (an earlier purchase counts only if
    earlier_date + 90 days <= row_date), so a row never sees its own flag. In addition `fit` keeps
    only the reference rows up to the last date of the rows it is fitted on, so in a CV fold the
    validation period is not in the history."""

    def __init__(self, customer_col="customer_id", date_col="purchase_date", horizon_days=90, smoothing=5,
                 reference=None):
        super().__init__(customer_col, date_col, horizon_days, smoothing)
        self.reference = reference             # DataFrame with columns customer_col, date_col, "repeat"

    def fit(self, X, y=None):
        ref = self.reference
        last = pd.to_datetime(X[self.date_col]).max()
        ref = ref[pd.to_datetime(ref[self.date_col]) <= last]
        return super().fit(ref, ref["repeat"])
