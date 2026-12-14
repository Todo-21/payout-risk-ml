"""Train and evaluate the failed-payout classifier.

Baseline: logistic regression (one-hot + scaled numerics)
Main model: LightGBM gradient-boosted trees with early stopping on a validation month.
Evaluation is on the most recent ~2 months, never seen during training or tuning.
"""
import json
from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, precision_recall_curve,
                             roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import CATEGORICAL, NUMERIC, build_features, load, time_split

FEATS = NUMERIC + CATEGORICAL
ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"; FIG = REPORTS / "figures"


def topk_metrics(y, p, frac):
    k = int(len(y) * frac)
    idx = np.argsort(-p)[:k]
    caught = y[idx].sum()
    return {"flag_share": frac, "precision": float(caught / k), "recall": float(caught / y.sum()),
            "lift": float((caught / k) / y.mean())}


def evaluate(name, y, p):
    return {"model": name, "roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
            "brier": float(brier_score_loss(y, p)),
            "top5pct": topk_metrics(y, p, 0.05), "top10pct": topk_metrics(y, p, 0.10)}


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    df = build_features(load())
    df = df[df["aml_pattern"] == ""]  # AML-injected rows belong to the other model
    tr, va, te = time_split(df)
    ytr, yva, yte = tr["failed"].values, va["failed"].values, te["failed"].values
    print(f"train {len(tr):,} ({ytr.mean():.2%} fail) | val {len(va):,} | test {len(te):,} ({yte.mean():.2%} fail)")

    # ---- baseline: logistic regression ----
    pre = ColumnTransformer([("num", StandardScaler(), NUMERIC),
                             ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)])
    logreg = make_pipeline(pre, LogisticRegression(max_iter=2000, class_weight="balanced"))
    logreg.fit(tr[FEATS], ytr)
    p_lr = logreg.predict_proba(te[FEATS])[:, 1]

    # ---- main: LightGBM ----
    params = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_child_samples=50,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
                  verbose=-1, seed=42)
    dtr = lgb.Dataset(tr[FEATS], ytr, categorical_feature=CATEGORICAL)
    dva = lgb.Dataset(va[FEATS], yva, reference=dtr)
    gbm = lgb.train(params, dtr, num_boost_round=3000, valid_sets=[dva],
                    callbacks=[lgb.early_stopping(100, verbose=False)])
    p_gbm = gbm.predict(te[FEATS], num_iteration=gbm.best_iteration)

    results = [evaluate("logistic_regression", yte, p_lr), evaluate("lightgbm", yte, p_gbm)]
    results[1]["best_iteration"] = int(gbm.best_iteration)

    # recall by failure stage when ops review the top 10% riskiest payouts
    k = int(len(te) * 0.10)
    flagged = np.zeros(len(te), bool); flagged[np.argsort(-p_gbm)[:k]] = True
    stage = te["failure_stage"].values
    by_stage = {s: float(flagged[stage == s].mean()) for s in sorted(set(stage)) if s != "settled"}

    imp = pd.Series(gbm.feature_importance("gain"), index=FEATS).sort_values(ascending=False)
    imp = (imp / imp.sum()).round(4)

    out = {"data": {"train_rows": len(tr), "val_rows": len(va), "test_rows": len(te),
                    "test_failure_rate": float(yte.mean()),
                    "test_period": [str(te["requested_at"].min().date()), str(te["requested_at"].max().date())]},
           "results": results, "lightgbm_recall_by_stage_top10pct": by_stage,
           "top_features_gain_share": imp.head(10).to_dict()}
    (REPORTS / "payout_metrics.json").write_text(json.dumps(out, indent=2))

    # ---- figures ----
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for name, p in [("Logistic regression", p_lr), ("LightGBM", p_gbm)]:
        pr, rc, _ = precision_recall_curve(yte, p)
        ax.plot(rc, pr, label=f"{name} (PR-AUC {average_precision_score(yte, p):.3f})")
    ax.axhline(yte.mean(), ls="--", c="grey", label=f"Base rate {yte.mean():.3f}")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title("Failed-payout model, test set")
    ax.legend(); fig.tight_layout(); fig.savefig(FIG / "payout_pr_curve.png", dpi=150)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    imp.head(12)[::-1].plot.barh(ax=ax, color="#4C72B0")
    ax.set_title("LightGBM feature importance (share of gain)"); fig.tight_layout()
    fig.savefig(FIG / "payout_feature_importance.png", dpi=150)

    for r in results:
        print(f"{r['model']:>20}: ROC-AUC {r['roc_auc']:.3f} | PR-AUC {r['pr_auc']:.3f} | "
              f"top-10% precision {r['top10pct']['precision']:.2%} recall {r['top10pct']['recall']:.2%} "
              f"lift {r['top10pct']['lift']:.1f}x")
    print("recall by stage (top 10%):", {k: round(v, 3) for k, v in by_stage.items()})
    print("top features:", imp.head(6).to_dict())


if __name__ == "__main__":
    main()
