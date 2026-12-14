# Payout Risk ML: predicting failed crypto-to-fiat payouts and flagging AML patterns

An end-to-end ML project on a crypto-to-fiat payout pipeline (POS → blockchain → custody → trading → bank).
It answers two questions an ops or risk team asks every day:

1. **Which payouts are likely to fail?** A LightGBM classifier scores each payout at request time so ops can act *before* it fails (bump the network fee, verify the bank account, route to a different rail).
2. **Which merchants are behaving suspiciously?** An unsupervised Isolation Forest scores each merchant-day against that merchant's own history and is compared with a simple structuring rule.

The idea came from my data analysis internship on a crypto-to-fiat platform, where I traced failed transactions across pipeline stages and flagged a sub-$10k structuring pattern with a threshold rule. That work was descriptive. This repo builds the predictive version.

> **Data note:** company data is confidential, so this project uses a **simulated dataset** produced by `src/generate_data.py`. The generator models the same pipeline stages and failure causes (underpriced on-chain fees, sweep errors under load, exchange timeouts on volatile days, ACH returns R01/R03/R04/R16). Every number below comes from running `./run_all.sh` with seed 42 and can be reproduced exactly.

## Results (test set = most recent 2 months, never used in training or tuning)

### 1. Failed-payout prediction
106,871 payouts, 300 merchants, 12 months. Failure rate ≈ 6%. Chronological split: train 71k / validation 17k / test 18k.

| Model | ROC-AUC | PR-AUC | Top 10% flagged: precision | Top 10% flagged: recall | Lift |
|---|---|---|---|---|---|
| Logistic regression (baseline) | 0.770 | 0.238 | 25.6% | 42.5% | 4.3x |
| **LightGBM** | **0.780** | **0.333** | **26.6%** | **44.2%** | **4.4x** |

* If ops review the 10% riskiest payouts, they catch **44% of all failures** (4.4x better than random review).
* Reviewing only the top 5% catches 32% of failures at 38% precision.
* LightGBM is much better calibrated than the class-weighted baseline (Brier score 0.048 vs 0.199), so its scores can be read as probabilities.
* Recall by failure stage (top 10%): on-chain drops 70%, ACH returns 30%, sweep errors 8%, trade failures 10%. On-chain and bank failures are driven by things known at request time (fee paid, account verification). Sweep and trade failures depend on what happens later in the pipeline, so they are harder to predict up front.
* Top features by gain: fee shortfall vs. recommended fee, fee ratio, asset, bank account verified, mempool congestion.
* Robustness: across 3 other random seeds, LightGBM ROC-AUC ranged 0.75 to 0.78 and top-10% recall 39% to 44%.

![PR curve](reports/figures/payout_pr_curve.png)

### 2. AML / anomaly detection
51,239 merchant-days, of which 186 (0.36%) contain an injected pattern (structuring, velocity burst, round-amount payouts). Labels are used **only for evaluation**.

| Detector | Alerts | Precision | Recall |
|---|---|---|---|
| Rule: 2+ payouts of $8k-$10k in 48h | 1,806 | 4.5% | 44.1% |
| Isolation Forest, same alert volume | 1,806 | 9.1% | 88.7% |
| **Isolation Forest, top 1% of merchant-days** | **512** | **24.6%** | **67.7%** |

* At 72% fewer alerts than the rule, Isolation Forest catches more suspicious days (68% vs 44%) with 5x the precision.
* The rule is good at the one thing it was written for (81% recall on structuring) but nearly blind to velocity bursts (17%) and round-amount patterns (14%). Isolation Forest top 1% recall: structuring 87%, round-amount 71%, velocity 30%.
* Features are normalised against each merchant's own 30/60-day baseline, so a large enterprise merchant making large payouts is not flagged just for being large. This is the false-positive problem the internship report warned about.
* ROC-AUC 0.987, PR-AUC 0.469.

![AML PR curve](reports/figures/aml_pr_curve.png)

## How to run
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
./run_all.sh            # Windows: run the three python commands inside run_all.sh
pytest -q               # leakage and split sanity checks
```
Outputs: `reports/payout_metrics.json`, `reports/aml_metrics.json`, and figures in `reports/figures/`.

## Project structure
```
src/generate_data.py       simulated pipeline + failure mechanisms + AML injections
src/features.py            leakage-safe feature engineering, chronological split
src/train_payout_model.py  logistic baseline vs LightGBM, metrics + figures
src/aml_detector.py        merchant-day features, rule baseline vs Isolation Forest
tests/test_no_leakage.py   checks that today's outcomes never leak into today's features
```

## Design decisions
* **Chronological split, not random.** Payment risk drifts over time; a random split leaks future patterns into training and inflates scores.
* **No leakage in merchant history.** A merchant's past failure rate uses outcomes from *previous days only* (with a smoothing prior for new merchants). There is a unit test for this.
* **PR-AUC and top-k metrics over accuracy.** With a 6% positive rate, a model that predicts "never fails" is 94% accurate and useless. Ops teams work from a review queue, so "what share of failures is in the top 10%" is the number that matters.
* **Unsupervised AML.** Real AML labels are rare and delayed (they come from investigations). Isolation Forest needs no labels; labels are kept only for scoring the detector.

## Limitations
* Simulated data: the absolute numbers show the method works on data with these mechanisms. They are not a claim about any real platform.
* Injected AML patterns are simpler than real laundering behaviour. A production system would add network features (shared wallets, bank accounts) and analyst feedback.
* The payout model scores at request time. A second model scoring after broadcast (with confirmation progress) would catch more of the sweep and trade failures.
