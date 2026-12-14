"""Feature engineering for the failed-payout model.

Rule we follow everywhere: a feature may only use information available at the
moment the payout is requested. Merchant history features therefore use
outcomes from *previous days only* (shifted by one day), never the current row.
"""
from pathlib import Path

import numpy as np
import pandas as pd

CATEGORICAL = ["tier", "region", "risk_profile", "asset", "venue", "payout_rail"]
NUMERIC = [
    "amount_usd", "log_amount", "fee_ratio", "fee_shortfall", "mempool_congestion",
    "market_vol", "queue_depth", "hour", "dayofweek", "is_weekend", "merchant_age_days",
    "bank_acct_new", "bank_acct_verified", "otc_eligible_on_exchange",
    "m_prior_fail_rate", "m_prior_txns", "m_txns_last_7d", "amount_vs_merchant_median",
]


ROOT = Path(__file__).resolve().parents[1]


def load(path=ROOT / "data" / "transactions.csv"):
    df = pd.read_csv(path, keep_default_na=False)
    df["requested_at"] = pd.to_datetime(df["requested_at"], format="ISO8601")
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("requested_at").reset_index(drop=True).copy()
    df["log_amount"] = np.log1p(df["amount_usd"])
    df["fee_shortfall"] = np.clip(1 - df["fee_ratio"], 0, None)
    df["hour"] = df["requested_at"].dt.hour
    df["dayofweek"] = df["requested_at"].dt.dayofweek
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
    df["otc_eligible_on_exchange"] = ((df["amount_usd"] >= 2500) & (df["venue"] == "EXCHANGE")).astype(int)
    for c in ["bank_acct_new", "bank_acct_verified", "vol_spike_day"]:
        df[c] = df[c].astype(str).str.lower().isin(["true", "1"]).astype(int)

    # --- merchant history, previous days only (no leakage) ---
    df["date"] = df["requested_at"].dt.normalize()
    daily = (df.groupby(["merchant_id", "date"])
               .agg(n=("failed", "size"), f=("failed", "sum")).reset_index()
               .sort_values(["merchant_id", "date"]))
    g = daily.groupby("merchant_id")
    daily["cum_n"] = g["n"].cumsum() - daily["n"]          # strictly before this day
    daily["cum_f"] = g["f"].cumsum() - daily["f"]
    # 7-day rolling count of previous days
    daily["m_txns_last_7d"] = (daily.set_index("date").groupby("merchant_id")["n"]
                               .transform(lambda s: s.rolling("7D", closed="left").sum())
                               .fillna(0).values)
    prior_global = 0.05  # smoothing prior so new merchants are not 0% or 100%
    daily["m_prior_fail_rate"] = (daily["cum_f"] + prior_global * 20) / (daily["cum_n"] + 20)
    daily["m_prior_txns"] = daily["cum_n"]
    df = df.merge(daily[["merchant_id", "date", "m_prior_fail_rate", "m_prior_txns", "m_txns_last_7d"]],
                  on=["merchant_id", "date"], how="left")

    # amount relative to the merchant's historical median (expanding, shifted)
    med = (df.groupby("merchant_id")["amount_usd"]
             .transform(lambda s: s.expanding().median().shift(1)))
    df["amount_vs_merchant_median"] = (df["amount_usd"] / med).fillna(1.0)

    for c in CATEGORICAL:
        df[c] = df[c].astype("category")
    return df


def time_split(df, train_frac=0.67, val_frac=0.16):
    """Chronological split: train on the past, tune on the next slice, test on the most recent."""
    t = df["requested_at"]
    q1, q2 = t.quantile(train_frac), t.quantile(train_frac + val_frac)
    return df[t < q1], df[(t >= q1) & (t < q2)], df[t >= q2]
