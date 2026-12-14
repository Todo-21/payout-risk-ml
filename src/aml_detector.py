"""AML / anomaly detection on merchant-day activity.

Two detectors, compared against injected ground-truth patterns:
  1. Rule baseline  - the simple structuring rule from the internship report:
                      2+ payouts between $8,000 and $10,000 from one merchant in 48h.
  2. Isolation Forest - unsupervised, on features normalised against each
                      merchant's OWN history (so a big enterprise merchant doing
                      big payouts is not automatically "anomalous").
Labels are used only for evaluation, never for training.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from features import load

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"; FIG = REPORTS / "figures"
AML_FEATS = ["velocity_ratio", "near_threshold_48h", "share_near_threshold", "share_round",
             "night_share", "amount_z", "log_n_txn"]


def merchant_day_table(tx: pd.DataFrame) -> pd.DataFrame:
    tx = tx.copy()
    tx["date"] = tx["requested_at"].dt.normalize()
    tx["near_thr"] = tx["amount_usd"].between(8000, 9999.99)
    tx["round_amt"] = (tx["amount_usd"] % 500 == 0)
    tx["night"] = tx["requested_at"].dt.hour < 6
    tx["is_aml"] = tx["aml_pattern"] != ""
    d = (tx.groupby(["merchant_id", "date"])
           .agg(n_txn=("txn_id", "size"), total_amt=("amount_usd", "sum"), mean_amt=("amount_usd", "mean"),
                n_near=("near_thr", "sum"), n_round=("round_amt", "sum"), n_night=("night", "sum"),
                label=("is_aml", "max"),
                pattern=("aml_pattern", lambda s: ",".join(sorted(set(s) - {""}))))
           .reset_index().sort_values(["merchant_id", "date"]))
    # fill missing days with zero so rolling windows are in calendar days
    g = d.set_index("date").groupby("merchant_id")
    prev_n = g["n_txn"].transform(lambda s: s.rolling("30D", closed="left").mean()).values
    prev_amt_mean = g["mean_amt"].transform(lambda s: s.rolling("60D", closed="left").mean()).values
    prev_amt_std = g["mean_amt"].transform(lambda s: s.rolling("60D", closed="left").std()).values
    near_prev = g["n_near"].transform(lambda s: s.rolling("2D").sum()).values  # today + yesterday
    d["velocity_ratio"] = d["n_txn"] / np.nan_to_num(prev_n, nan=1.0).clip(min=0.5)
    d["amount_z"] = ((d["mean_amt"] - prev_amt_mean) / np.nan_to_num(prev_amt_std, nan=1.0).clip(min=1.0))
    d["amount_z"] = d["amount_z"].fillna(0).clip(-10, 10)
    d["near_threshold_48h"] = near_prev
    d["share_near_threshold"] = d["n_near"] / d["n_txn"]
    d["share_round"] = d["n_round"] / d["n_txn"]
    d["night_share"] = d["n_night"] / d["n_txn"]
    d["log_n_txn"] = np.log1p(d["n_txn"])
    # merchant needs ~2 weeks of history before baselines mean anything
    first = d.groupby("merchant_id")["date"].transform("min")
    return d[d["date"] >= first + pd.Timedelta(days=14)].reset_index(drop=True)


def at_budget(y, score, k):
    idx = np.argsort(-score)[:k]
    return {"alerts": int(k), "precision": float(y[idx].mean()), "recall": float(y[idx].sum() / y.sum())}


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    d = merchant_day_table(load())
    y = d["label"].astype(int).values
    print(f"merchant-days: {len(d):,} | suspicious: {y.sum()} ({y.mean():.2%})")

    # 1) rule baseline
    rule = (d["near_threshold_48h"] >= 2).values
    rule_res = {"alerts": int(rule.sum()), "precision": float(y[rule].mean()) if rule.any() else 0.0,
                "recall": float(y[rule].sum() / y.sum())}

    # 2) isolation forest
    X = d[AML_FEATS].values
    iso = IsolationForest(n_estimators=300, contamination="auto", random_state=42).fit(X)
    score = -iso.score_samples(X)  # higher = more anomalous
    budget = int(round(len(d) * 0.01))  # analysts review the top 1% of merchant-days
    iso_res = {"roc_auc": float(roc_auc_score(y, score)), "pr_auc": float(average_precision_score(y, score)),
               "top1pct": at_budget(y, score, budget)}

    # fair comparison: Isolation Forest with the same number of alerts as the rule
    iso_res["at_rule_alert_volume"] = at_budget(y, score, max(1, int(rule.sum())))

    top = np.zeros(len(d), bool); top[np.argsort(-score)[:budget]] = True
    by_pattern = {}
    for p in ["structuring", "velocity", "round_trip"]:
        m = d["pattern"].str.contains(p).values
        by_pattern[p] = {"merchant_days": int(m.sum()),
                         "rule_recall": float(rule[m].mean()), "iforest_top1pct_recall": float(top[m].mean())}

    out = {"merchant_days": len(d), "suspicious_merchant_days": int(y.sum()),
           "rule_baseline": rule_res, "isolation_forest": iso_res,
           "recall_by_pattern": by_pattern}
    (REPORTS / "aml_metrics.json").write_text(json.dumps(out, indent=2))

    fig, ax = plt.subplots(figsize=(6, 4.5))
    pr, rc, _ = precision_recall_curve(y, score)
    ax.plot(rc, pr, label=f"Isolation Forest (PR-AUC {iso_res['pr_auc']:.3f})")
    ax.scatter([rule_res["recall"]], [rule_res["precision"]], c="red", zorder=3, label="Rule: 2+ txns $8-10k in 48h")
    ax.axhline(y.mean(), ls="--", c="grey", label=f"Base rate {y.mean():.3f}")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title("AML detector, merchant-days")
    ax.legend(); fig.tight_layout(); fig.savefig(FIG / "aml_pr_curve.png", dpi=150)

    print("rule      :", rule_res)
    print("iforest   :", iso_res)
    print("by pattern:", by_pattern)


if __name__ == "__main__":
    main()
