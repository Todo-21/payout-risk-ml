"""
Synthetic crypto-to-fiat payout data generator.

Why synthetic? Real payment data is confidential. This generator reproduces the
*structure* of a crypto-to-fiat pipeline (Requested -> Broadcast -> Confirmed ->
Swept -> Executed -> Settled) and its main failure drivers, so the modelling
code is realistic and every number in the README is reproducible with one command.

Failure mechanisms simulated (each one has a clear business owner):
  * on-chain drop      : network fee underpriced vs. mempool congestion
  * custody sweep error: worker/queue overload on busy days
  * trade failure      : exchange API timeouts, worse on volatile days
  * ACH return         : unverified / newly added bank accounts (R03/R04),
                         insufficient funds (R01), frozen accounts (R16)

AML patterns injected for a small set of merchants (ground truth for evaluation):
  * structuring   : several payouts just under the $10,000 reporting threshold
  * velocity burst: sudden spike in count vs. the merchant's own baseline
  * round-tripping: many round-number amounts at odd hours

Usage:
    python src/generate_data.py --n-merchants 300 --days 365 --seed 42
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ASSETS = ["BTC", "ETH", "SOL", "USDT", "USDC"]
ASSET_W = [0.30, 0.25, 0.10, 0.20, 0.15]
# median confirmation minutes; how sensitive an asset is to fee underpricing
ASSET_CONF_MIN = {"BTC": 36.7, "ETH": 3.0, "SOL": 0.5, "USDT": 3.0, "USDC": 3.0}
ASSET_FEE_SENS = {"BTC": 1.6, "ETH": 1.0, "SOL": 0.4, "USDT": 1.0, "USDC": 1.0}
TIERS = {"small": (0.55, 300, 0.9), "mid": (0.32, 1500, 0.9), "enterprise": (0.13, 6000, 0.8)}
# tier: (share of merchants, median ticket $, lognormal sigma)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def make_merchants(rng, n):
    tiers = rng.choice(list(TIERS), size=n, p=[v[0] for v in TIERS.values()])
    m = pd.DataFrame({
        "merchant_id": [f"M{i:04d}" for i in range(n)],
        "tier": tiers,
        "region": rng.choice(["US-East", "US-West", "EU", "LATAM", "APAC"], size=n),
        "risk_profile": rng.choice(["low", "medium", "high"], size=n, p=[0.6, 0.3, 0.1]),
        "onboarded_days_ago": rng.integers(30, 5 * 365, size=n),
        # each merchant's POS integration has its own fee-setting quality
        "fee_bias": rng.normal(0.0, 0.12, size=n),
        "verified_share": rng.beta(8, 2, size=n),
    })
    base_rate = {"small": 0.4, "mid": 1.2, "enterprise": 3.5}
    m["daily_txn_rate"] = m["tier"].map(base_rate) * rng.lognormal(0, 0.35, size=n)
    return m


def make_daily_market(rng, days, start):
    dates = pd.date_range(start, periods=days, freq="D")
    vol = rng.lognormal(np.log(0.025), 0.25, size=days)          # realized daily vol
    spike_days = rng.choice(days, size=max(1, int(days * 0.07)), replace=False)
    vol[spike_days] *= rng.uniform(2.5, 4.0, size=len(spike_days))
    congestion = np.clip(rng.normal(0.4, 0.15, size=days) + 0.6 * (vol / vol.max()), 0, 1.5)
    queue = 50 * (1 + 3 * (vol / vol.max())) * rng.lognormal(0, 0.2, size=days)
    return pd.DataFrame({"date": dates, "market_vol": vol, "mempool_congestion": congestion,
                         "queue_depth": queue, "vol_spike_day": np.isin(np.arange(days), spike_days)})


def make_transactions(rng, merchants, market):
    rows = []
    for _, mk in market.iterrows():
        weekend = mk["date"].dayofweek >= 5
        mult = 0.55 if weekend else 1.0
        counts = rng.poisson(merchants["daily_txn_rate"].values * mult)
        for mi in np.nonzero(counts)[0]:
            rows.append((mi, mk.name, counts[mi]))
    mi_idx = np.repeat([r[0] for r in rows], [r[2] for r in rows])
    day_idx = np.repeat([r[1] for r in rows], [r[2] for r in rows])
    n = len(mi_idx)
    M = merchants.iloc[mi_idx].reset_index(drop=True)
    K = market.iloc[day_idx].reset_index(drop=True)

    hour = rng.choice(24, size=n, p=_hour_profile())
    ts = K["date"] + pd.to_timedelta(hour, unit="h") + pd.to_timedelta(rng.integers(0, 3600, n), unit="s")
    asset = rng.choice(ASSETS, size=n, p=ASSET_W)
    med = M["tier"].map({k: v[1] for k, v in TIERS.items()}).values
    sig = M["tier"].map({k: v[2] for k, v in TIERS.items()}).values
    amount = np.round(np.clip(rng.lognormal(np.log(med), sig), 5, 49_000), 2)

    # fee paid relative to the recommended fee at broadcast (1.0 = exactly recommended)
    fee_ratio = np.exp(rng.normal(0.05, 0.25, n) + M["fee_bias"].values)
    venue = np.where(amount >= 2500, np.where(rng.random(n) < 0.8, "OTC", "EXCHANGE"), "EXCHANGE")
    new_bank_acct = rng.random(n) < 0.06
    acct_verified = (rng.random(n) < M["verified_share"].values) & ~new_bank_acct
    rail = np.where(rng.random(n) < 0.15, "RTP", "ACH")

    df = pd.DataFrame({
        "txn_id": [f"T{i:07d}" for i in range(n)],
        "requested_at": ts, "merchant_id": M["merchant_id"], "tier": M["tier"],
        "region": M["region"], "risk_profile": M["risk_profile"],
        "merchant_age_days": M["onboarded_days_ago"].values + day_idx,
        "asset": asset, "amount_usd": amount, "fee_ratio": fee_ratio.round(3),
        "mempool_congestion": K["mempool_congestion"].values.round(3),
        "market_vol": K["market_vol"].values.round(4), "queue_depth": K["queue_depth"].values.round(1),
        "vol_spike_day": K["vol_spike_day"].values, "venue": venue, "payout_rail": rail,
        "bank_acct_new": new_bank_acct, "bank_acct_verified": acct_verified,
    })
    return df.sort_values("requested_at").reset_index(drop=True)


def _hour_profile():
    p = np.array([1, 1, 1, 1, 1, 2, 3, 5, 7, 8, 8, 8, 8, 8, 8, 8, 7, 7, 6, 5, 4, 3, 2, 1], float)
    return p / p.sum()


def simulate_outcomes(rng, df):
    n = len(df)
    sens = df["asset"].map(ASSET_FEE_SENS).values
    under = np.clip(1.0 - df["fee_ratio"].values, 0, None)
    logit_chain = -6.2 + 9.0 * under * sens * (0.5 + df["mempool_congestion"].values) + 0.8 * df["mempool_congestion"].values
    p_chain = sigmoid(logit_chain)
    p_sweep = sigmoid(-6.0 + 0.012 * df["queue_depth"].values)
    vol_z = df["market_vol"].values / 0.025
    p_trade = sigmoid(-6.4 + 0.45 * vol_z + 0.6 * (df["venue"].values == "EXCHANGE") * (df["amount_usd"].values > 2500))
    risk = df["risk_profile"].map({"low": 0.0, "medium": 0.4, "high": 1.0}).values
    p_bank = sigmoid(-6.0 + 2.4 * (~df["bank_acct_verified"].values) + 1.0 * df["bank_acct_new"].values
                     + 0.7 * risk - 0.6 * (df["payout_rail"].values == "RTP")
                     + 0.25 * np.log1p(df["amount_usd"].values / 1000))
    # unobserved noise: some failures are not predictable from features (as in real life)
    p_noise = 0.004

    stage = np.full(n, "settled", dtype=object)
    u = rng.random((n, 5))
    for i, (p, name) in enumerate([(p_chain, "onchain_drop"), (p_sweep, "sweep_error"),
                                   (p_trade, "trade_failure"), (p_bank, "ach_return"),
                                   (np.full(n, p_noise), "other")]):
        hit = (stage == "settled") & (u[:, i] < p)
        stage[hit] = name
    df["failure_stage"] = stage
    df["failed"] = (stage != "settled").astype(int)
    codes = rng.choice(["R01", "R03", "R04", "R08", "R16"], size=n, p=[0.35, 0.2, 0.15, 0.1, 0.2])
    df["ach_return_code"] = np.where(stage == "ach_return", codes, "")
    return df


def inject_aml(rng, df, merchants, share=0.08):
    """Append suspicious activity for a few merchants and label it."""
    df["aml_pattern"] = ""
    bad = rng.choice(merchants["merchant_id"], size=max(2, int(len(merchants) * share)), replace=False)
    start, end = df["requested_at"].min(), df["requested_at"].max()
    extra = []
    for mid in bad:
        mrow = df[df["merchant_id"] == mid].iloc[0] if (df["merchant_id"] == mid).any() else None
        if mrow is None:
            continue
        mm = merchants.set_index("merchant_id").loc[mid]
        rate = mm["daily_txn_rate"]
        med = TIERS[mm["tier"]][1]
        for _ in range(rng.integers(4, 10)):  # episodes per merchant
            day = start + pd.Timedelta(days=int(rng.integers(20, (end - start).days)))
            kind = rng.choice(["structuring", "velocity", "round_trip"])
            if kind == "structuring":
                # a few payouts just under the $10k reporting threshold over ~2 days
                k = rng.integers(2, 6)
                amts = rng.uniform(8000, 9990, k)
                hours = rng.uniform(0, 48, k)
            elif kind == "velocity":
                # normal-looking amounts, but 3-8x the merchant's usual daily count
                k = int(rng.poisson(rate * rng.uniform(3, 8))) + 3
                amts = np.clip(rng.lognormal(np.log(med), 0.9, k), 5, 49_000)
                hours = rng.uniform(0, 24, k)
            else:
                # round-number payouts in the merchant's usual size range, half at night
                k = rng.integers(3, 8)
                amts = np.maximum(500, np.round(rng.lognormal(np.log(med), 0.6, k) / 500) * 500)
                hours = np.where(rng.random(k) < 0.5, rng.uniform(0, 6, k), rng.uniform(6, 24, k))
            for a, h in zip(amts, hours):
                r = mrow.copy()
                r["requested_at"] = day.normalize() + pd.Timedelta(hours=float(h))
                r["amount_usd"] = round(float(a), 2)
                r["aml_pattern"] = kind
                extra.append(r)
    ext = pd.DataFrame(extra)
    ext["txn_id"] = [f"X{i:07d}" for i in range(len(ext))]
    # outcomes for injected rows are drawn the same way as normal rows
    out = pd.concat([df, ext], ignore_index=True).sort_values("requested_at").reset_index(drop=True)
    return out, list(bad)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-merchants", type=int, default=300)
    ap.add_argument("--days", type=int, default=365)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "data"))
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    merchants = make_merchants(rng, a.n_merchants)
    market = make_daily_market(rng, a.days, "2025-09-01")
    tx = make_transactions(rng, merchants, market)
    tx, bad = inject_aml(rng, tx, merchants)
    tx = simulate_outcomes(rng, tx)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tx.to_csv(out / "transactions.csv", index=False)
    merchants.to_csv(out / "merchants.csv", index=False)
    market.to_csv(out / "daily_market.csv", index=False)
    print(f"transactions: {len(tx):,} | merchants: {len(merchants)} | failure rate: {tx['failed'].mean():.2%}")
    print(tx["failure_stage"].value_counts().to_string())
    print(f"AML-labelled txns: {(tx['aml_pattern'] != '').sum()} across {len(bad)} merchants")


if __name__ == "__main__":
    main()
