"""Sanity checks an interviewer may ask about: no future data leaks into features."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from features import build_features, time_split  # noqa: E402
from generate_data import make_daily_market, make_merchants, make_transactions, simulate_outcomes  # noqa: E402


def small_df():
    rng = np.random.default_rng(0)
    m = make_merchants(rng, 20)
    tx = make_transactions(rng, m, make_daily_market(rng, 60, "2026-01-01"))
    tx = simulate_outcomes(rng, tx)
    tx["aml_pattern"] = ""
    return tx


def test_history_feature_ignores_same_day_outcomes():
    df = small_df()
    a = build_features(df)
    flipped = df.copy()
    last_day = flipped["requested_at"].dt.normalize().max()
    mask = flipped["requested_at"].dt.normalize() == last_day
    flipped.loc[mask, "failed"] = 1 - flipped.loc[mask, "failed"]
    b = build_features(flipped)
    # changing today's outcomes must not change today's features
    pd.testing.assert_series_equal(a["m_prior_fail_rate"], b["m_prior_fail_rate"])


def test_time_split_is_chronological():
    tr, va, te = time_split(build_features(small_df()))
    assert tr["requested_at"].max() < va["requested_at"].min() <= va["requested_at"].max() < te["requested_at"].min()
