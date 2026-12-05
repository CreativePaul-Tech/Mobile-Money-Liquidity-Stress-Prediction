# Mobile Money Liquidity Stress Prediction

An end-to-end machine learning pipeline that predicts whether mobile money subscribers will experience **next-30-day liquidity stress** (short-term cash crunches) using 6 months of historical wallet balances, transaction inflows/outflows, and customer profile data.

---

## 1. Problem Statement & Business Context
In mobile money ecosystems, sudden cash depletion disrupts customer bill payments, peer-to-peer transfers, and merchant transactions—eroding both customer retention and platform fee revenue (`ARPU`).

* **Objective:** Predict binary `liquidity_stress_next_30d` (`0` = No Stress, `1` = Liquidity Stress) across **30,000 unseen subscribers** using **40,000 labeled training records** spanning 6 consecutive months (`m1`–`m6`).
* **Key Challenge:** Significant **85.0% / 15.0% class imbalance** (`34,000` non-stressed vs. `6,000` stressed subscribers), making raw accuracy misleading and requiring stratified validation, minority-focused metrics (`PR-AUC`, `ROC-AUC`, `F1`), and probability threshold calibration.

---

## 2. Exploratory Data Analysis (EDA) Highlights
Targeted visualizations uncovered four core patterns that shaped feature engineering and model selection:
1. **85/15 Class Imbalance:** Confirmed why a naive majority-class baseline achieves `85.0%` accuracy with `0.0000` F1 score, motivating 5-fold `StratifiedKFold` validation.
2. **Customer Segment Risk (`HVC` vs. `MVC`):** Surprisingly, **High-Value Customers (`HVC`)** recorded the highest stress rate (~19%), ahead of Low-Value Customers (`LVC`, ~17%), whereas **Mid-Value Customers (`MVC`)** were the most stable (~12.5%).
3. **Mid-Window Balance Regime Shift (`Month 3` to `Month 4`):** Non-stressed subscribers maintained steady median daily balances above `5,100`, while stressed subscribers held low balances in `m1`–`m3` (`~3,400`), spiked in `m4` (`~4,630`), and dipped/stagnated in `m5`–`m6`.
4. **Weak Demographic Separation & Heavy Financial Skew:** Static attributes (`age`, `gender`, `smartphone`) showed virtually flat ~15% stress rates across categories, while monetary variables (`arpu` and channel values) were heavily right-skewed—favoring tree-based ensemble models.

---

## 3. Feature Engineering & Preprocessing
All transformations were designed row-by-row or fitted inside cross-validation folds to prevent data leakage:
* **6-Month Balance Trajectory (`4` features):** `bal_6m_mean`, `bal_6m_std`, `bal_recent_vs_early` (`m4–m6` average minus `m1–m3` average), and `bal_m6_vs_mean_ratio`.
* **Month 6 Immediate Cashflow (`2` features):** `m6_net_cashflow` (total inflows minus total outflows) and `m6_outflow_to_inflow_ratio`.
* **6-Month Cumulative Volume (`3` features):** `total_6m_inflow`, `total_6m_outflow`, and `total_6m_net_cashflow` across all 7 transaction channels (`received`, `deposit`, `transfer_from_bank`, `withdraw`, `mm_send`, `paybill`, `merchantpay`).
* **Relative Cash Cushion (`1` feature):** `m6_bal_to_arpu_ratio` measuring recent wallet buffer relative to normal revenue scale.
* **Encoding & Alignment:** Binary mapping (`0/1`) for `gender` and `smartphone`, plus `OneHotEncoder` for `region`, `segment`, and `earning_pattern`—yielding an aligned **202-feature matrix** with `ID` excluded from training.

---

## 4. Modeling, Tuning & Validation Results (5-Fold `StratifiedKFold`)

### Baseline & Multi-Model Leaderboard
Five distinct model families were benchmarked across the exact same 5 stratified folds (with leak-free `MinMaxScaler` applied inside each fold):

| Rank | Model | Mean ROC-AUC | Mean PR-AUC | Mean F1 | Mean Accuracy |
| :---: | :--- | :---: | :---: | :---: | :---: |
| — | Dummy Baseline (`most_frequent`) | 0.5000 | 0.1500 | 0.0000 | 0.8500 |
| **1** | **HistGradientBoostingClassifier** | **0.8868** | **0.6414** | **0.5663** | 0.8267 |
| **2** | GradientBoostingClassifier | 0.8514 | 0.5567 | 0.3424 | 0.8722 |
| **3** | RandomForestClassifier | 0.8513 | 0.5574 | 0.5354 | 0.8300 |
| **4** | DecisionTreeClassifier | 0.7976 | 0.4042 | 0.4569 | 0.7349 |
| **5** | LogisticRegression | 0.7666 | 0.3980 | 0.4112 | 0.6974 |

### Hyperparameter Tuning & Threshold Optimization
* **Tuned Champion (`HistGradientBoostingClassifier`):** Adjusting `learning_rate=0.04`, `max_leaf_nodes=45`, `min_samples_leaf=50`, and `l2_regularization=5.0` improved 5-fold CV **ROC-AUC to `0.8896`** (`0.8893` overall Out-of-Fold ROC-AUC and **`0.6501` OOF PR-AUC**).
* **Probability Threshold Tuning:** Scanning thresholds (`0.20`–`0.80`) on honest out-of-fold probabilities raised the decision cutoff from `0.50` to **`0.62`**, boosting **F1 Score from `0.5776` to `0.6022`**.
* **Test Set Calibration:** Averaging 5-fold test probabilities at threshold `0.62` predicted **82.91% (`0`)** and **17.09% (`1`)** across the 30,000 unseen subscribers—closely matching the training distribution.

---

## 5. Strategic Business Recommendations
1. **Protect High-Value Customers (`HVC`) with Micro-Liquidity Bridges:** Offer pre-approved short-term overdrafts or instant micro-credit to high-risk `HVC` users (`probability >= 0.62`) to prevent cash crunches from eroding high-volume transaction fees.
2. **Automate Savings Nudges After Sudden Inflow Spikes:** Prompt subscribers to lock 10%–15% into an emergency reserve whenever monthly deposits spike above their 3-month baseline.
3. **Shift Underwriting from Demographics to Behavioral Cashflow:** Replace static demographic rules (`age`, `gender`, `smartphone`) with 6-month balance trajectory and net cashflow metrics to expand financial inclusion.
4. **Deploy Tiered Interventions:** Reserve higher-cost credit/fee-waiver offers for subscribers above the `0.62` threshold (~17.1%), while sending zero-cost budgeting alerts to moderate-risk users (`0.45`–`0.61`).

---

## 6. Repository Structure
```text
mobile-money-liquidity-stress-prediction/
├── notebook.ipynb                        # Full EDA, feature engineering, CV modeling & analysis
├── liquidity_stress_predictions.csv      # Final 30,000 test set risk probabilities & labels
└── README.md                             # Project overview, methodology & business takeaways
```
---

## 7. Tech Stack
* Language: Python 3

* Data Manipulation & Visualization: pandas, numpy, matplotlib, seaborn
* Machine Learning & Validation: scikit-learn (StratifiedKFold, OneHotEncoder,
MinMaxScaler, HistGradientBoostingClassifier, RandomForestClassifier,     GradientBoostingClassifier, LogisticRegression)