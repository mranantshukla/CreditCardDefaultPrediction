# Credit Card Behaviour Score Prediction

**Finance Club, IIT Roorkee — Open Project Summer 2025 (Project 2)**
Anant Shukla · Enrollment No. 23113024

The goal is a forward-looking **Behaviour Score**: a classifier that predicts whether a credit-card customer will default in the next billing cycle. It is built to be financially interpretable, so that the bank can act early and manage credit exposure. The full brief is in [`docs/Problem_Statement_Finclub_Summer_Project_2_2025.pdf`](docs/Problem_Statement_Finclub_Summer_Project_2_2025.pdf).

## Deliverables

| Deliverable | Location |
|---|---|
| Prediction file (`Customer`, `next_month_default`) | [`outputs/submission_23113024.csv`](outputs/submission_23113024.csv) |
| Code (executed notebook with all outputs) | [`notebooks/Credit_Behaviour_Score.ipynb`](notebooks/Credit_Behaviour_Score.ipynb) |
| Feature-engineering module | [`src/features.py`](src/features.py) |
| Report (PDF) | [`reports/Report_23113024.pdf`](reports/Report_23113024.pdf) |
| Probabilities and behaviour scores for validation customers | [`outputs/validation_scored_with_probabilities.csv`](outputs/validation_scored_with_probabilities.csv) |

## Repository layout

```
├── data/
│   ├── train_dataset_final1.csv        # 25,247 labelled customers
│   └── validate_dataset_final.csv      # 5,016 unlabelled customers to score
├── docs/
│   └── Problem_Statement_Finclub_Summer_Project_2_2025.pdf
├── notebooks/
│   └── Credit_Behaviour_Score.ipynb    # end-to-end analysis and modelling
├── src/
│   └── features.py                     # cleaning and feature engineering (shared by train and validation)
├── scripts/
│   └── build_report.py                 # builds the PDF report from notebook outputs
├── outputs/                            # submission, metrics (results.json), comparison tables
└── reports/
    ├── Report_23113024.pdf
    └── figures/                        # every chart used in the report
```

## Reproduce

```bash
pip install -r requirements.txt
```

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/Credit_Behaviour_Score.ipynb
```

```bash
python scripts/build_report.py
```

All randomness is seeded (`SEED = 42`). A full run takes roughly 20 minutes on 4 CPU cores, most of it in the hyper-parameter search.

## Approach in brief

1. **Cleaning.** Missing ages (0.5%) are filled with the training median plus a missing-value flag. Undocumented codes (education 0, 5, 6 and marriage 0) are mapped to "Others". **No rows are dropped.**
2. **EDA and financial insight.** The notebook looks at default rates by segment, delinquency trajectories, delinquency streaks, repayment ratios, the utilisation curve, the utilisation x delinquency interaction, and WoE / Information Value.
3. **Feature engineering.** There are 55 features: delinquency depth and streaks, transactor / revolver / dormant usage counts, monthly utilisation and its trend, headroom, timing-correct repayment ratios (`pay_amt{m}` / `Bill_amt{m+1}`), balance dynamics, and a stress interaction.
4. **Evaluation design.** **F2** is the primary metric, because a missed defaulter costs far more than a false alarm. PR-AUC, ROC-AUC and Brier score are tracked as well. A 20% hold-out is kept untouched, and all selection is done with 5-fold stratified CV, with any resampling done inside the folds.
5. **Class imbalance.** No handling, class weighting, SMOTE and undersampling were compared for Logistic Regression and LightGBM. **Class weighting** was chosen.
6. **Models.** Logistic Regression, Decision Tree, Random Forest, XGBoost and LightGBM were compared, then XGBoost and LightGBM were tuned (PR-AUC objective) and a blend was tested. The final model is a **tuned XGBoost**, chosen by a rule fixed in advance (best average of OOF F2 and hold-out F2).
7. **Threshold.** The cut-off is the one that maximises F2 on out-of-fold probabilities. It was bootstrapped for stability and cross-checked against a 5:1 FN:FP cost curve.
8. **Explainability and business use.** SHAP shows what drives each prediction. Probabilities are converted to a points-based score (600 points at 19:1 odds, 40 points to double the odds) and split into deciles with an action policy for each band.

## Key results

| Set | Threshold | Accuracy | Precision | Recall | F1 | **F2** | ROC-AUC |
|---|---|---|---|---|---|---|---|
| Train, 5-fold out-of-fold | 0.365 | 0.620 | 0.310 | 0.812 | 0.449 | **0.614** | 0.789 |
| Hold-out 20% (fit on 80%) | 0.350 | 0.598 | 0.303 | 0.849 | 0.446 | **0.624** | 0.795 |

* The model catches about **81% of next-month defaulters** and about **76% of the defaulted outstanding balance**.
* The riskiest score decile defaults at about 65%, against under 3% for the safest decile. The riskiest 30% of customers contain about 65% of all defaults.
* The main drivers are recent arrears depth (worst status in the last 3 months, `pay_0`, the number of late months), then headroom (limit minus balance), repayment amounts and balance growth. Demographics add little.

*Exact numbers are in [`outputs/results.json`](outputs/results.json) and the notebook.*
