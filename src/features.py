"""Data cleaning and financially-motivated feature engineering.

Column conventions (from the problem statement):
    pay_0, pay_2 ... pay_6        repayment status, pay_0 = most recent month, pay_6 = oldest
                                  -2 no consumption, -1 paid in full, 0 revolving (min. paid),
                                  >=1 months of delay
    Bill_amt1 ... Bill_amt6       statement balance, 1 = most recent, 6 = six months ago
    pay_amt1 ... pay_amt6         amount paid in month m towards the bill of month m-1, so
                                  pay_amt{m} settles Bill_amt{m+1}

Every transformation here is stateless (row-wise) except the median used to fill
missing ages, which is learnt on the training data only and passed in explicitly.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TARGET = "next_month_default"
ID_COL = "Customer_ID"

PAY_STATUS = ["pay_0", "pay_2", "pay_3", "pay_4", "pay_5", "pay_6"]          # recent -> old
BILL = [f"Bill_amt{i}" for i in range(1, 7)]                                  # recent -> old
PAY_AMT = [f"pay_amt{i}" for i in range(1, 7)]                                # recent -> old

RAW_NUMERIC = ["LIMIT_BAL", "age", *PAY_STATUS, *BILL, *PAY_AMT, "AVG_Bill_amt", "PAY_TO_BILL_ratio"]
CATEGORICAL = ["sex", "education", "marriage"]


# --------------------------------------------------------------------------------------
# Cleaning
# --------------------------------------------------------------------------------------
def clean(df: pd.DataFrame, age_median: float) -> pd.DataFrame:
    """Fix undocumented category codes and missing values.

    * education codes 0, 5, 6 are not in the data dictionary -> mapped to 4 ("Others")
    * marriage code 0 is not in the data dictionary            -> mapped to 3 ("Others")
    * age has ~0.5% missing values                             -> training median + a flag
    """
    df = df.copy()
    df["education"] = df["education"].replace({0: 4, 5: 4, 6: 4})
    df["marriage"] = df["marriage"].replace({0: 3})
    df["age_missing"] = df["age"].isna().astype(int)
    df["age"] = df["age"].fillna(age_median)
    return df


# --------------------------------------------------------------------------------------
# Feature engineering helpers
# --------------------------------------------------------------------------------------
def _leading_streak(mask: np.ndarray) -> np.ndarray:
    """Length of the run of True values starting at column 0 (the most recent month)."""
    # cumprod turns everything after the first False into 0
    return np.cumprod(mask, axis=1).sum(axis=1)


def _longest_streak(mask: np.ndarray) -> np.ndarray:
    best = np.zeros(mask.shape[0], dtype=int)
    cur = np.zeros(mask.shape[0], dtype=int)
    for j in range(mask.shape[1]):
        cur = np.where(mask[:, j], cur + 1, 0)
        best = np.maximum(best, cur)
    return best


def _row_slope(values: np.ndarray) -> np.ndarray:
    """OLS slope of each row against time, oriented oldest -> newest.

    Input columns are recent -> old, so we flip them; a positive slope means the
    quantity has been *rising* towards the most recent month.
    """
    y = values[:, ::-1]
    t = np.arange(y.shape[1], dtype=float)
    t = t - t.mean()
    return (y - y.mean(axis=1, keepdims=True)) @ t / (t ** 2).sum()


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Add behavioural / financial features. Works on train and validation alike."""
    df = df.copy()
    eps = 1.0
    limit = df["LIMIT_BAL"].astype(float).clip(lower=1)

    status = df[PAY_STATUS].to_numpy()
    bills = df[BILL].to_numpy(dtype=float)
    pays = df[PAY_AMT].to_numpy(dtype=float)

    # ---- 1. Delinquency (repayment status) ------------------------------------------
    delinquent = status >= 1
    df["delinq_months"] = delinquent.sum(axis=1)                  # how many of last 6 months late
    df["delinq_recent_streak"] = _leading_streak(delinquent)        # consecutive late months up to now
    df["delinq_longest_streak"] = _longest_streak(delinquent)
    df["max_delay"] = status.max(axis=1)
    df["max_delay_recent3"] = status[:, :3].max(axis=1)
    df["delay_sum"] = np.clip(status, 0, None).sum(axis=1)        # total months of arrears accrued
    df["pay_status_mean"] = status.mean(axis=1)
    df["pay_status_trend"] = status[:, 0] - status[:, 3:].mean(axis=1)  # worsening if > 0
    df["serious_delinq"] = (status >= 2).any(axis=1).astype(int)   # 60+ days past due ever
    df["paid_full_months"] = (status == -1).sum(axis=1)           # transactor behaviour
    df["no_use_months"] = (status == -2).sum(axis=1)              # dormant account months
    df["revolving_months"] = (status == 0).sum(axis=1)            # revolver behaviour
    df["ever_late_to_current"] = (delinquent[:, 1:].any(axis=1) & ~delinquent[:, 0]).astype(int)
    df["status_volatility"] = status.std(axis=1)
    for c in ["pay_0", "pay_2"]:
        df[f"{c}_is_late"] = (df[c] >= 1).astype(int)

    # ---- 2. Utilisation --------------------------------------------------------------
    util = bills / limit.to_numpy()[:, None]
    for i in range(6):
        df[f"util_{i + 1}"] = util[:, i]
    df["util_recent"] = util[:, 0]
    df["util_mean"] = util.mean(axis=1)
    df["util_max"] = util.max(axis=1)
    df["util_trend"] = _row_slope(util)                          # rising utilisation is a stress signal
    df["util_over_limit_months"] = (util > 1.0).sum(axis=1)
    df["util_high_months"] = (util > 0.8).sum(axis=1)
    df["headroom"] = (limit - df["Bill_amt1"]).clip(lower=-limit)  # remaining available credit
    df["log_limit"] = np.log1p(limit)

    # ---- 3. Repayment capacity / consistency -----------------------------------------
    # pay_amt{m} settles Bill_amt{m+1}: compare each payment with the bill it was meant to clear
    owed = np.clip(bills[:, 1:], 0, None)                            # Bill_amt2..6
    paid = pays[:, :5]                                               # pay_amt1..5
    rep_ratio = np.where(owed > eps, np.clip(paid / np.maximum(owed, eps), 0, 2), np.nan)
    for i in range(5):
        df[f"repay_ratio_{i + 1}"] = rep_ratio[:, i]
    with np.errstate(all="ignore"):
        df["repay_ratio_mean"] = np.nanmean(rep_ratio, axis=1)
        df["repay_ratio_min"] = np.nanmin(rep_ratio, axis=1)
    # no outstanding bill at all -> treat as fully repaid
    df["repay_ratio_mean"] = df["repay_ratio_mean"].fillna(1.0)
    df["repay_ratio_min"] = df["repay_ratio_min"].fillna(1.0)
    for i in range(5):
        df[f"repay_ratio_{i + 1}"] = df[f"repay_ratio_{i + 1}"].fillna(1.0)
    df["min_pay_months"] = ((rep_ratio < 0.1) & (owed > eps)).sum(axis=1)  # paying ~minimum only
    df["zero_pay_months"] = ((pays <= eps) & (np.clip(np.c_[bills[:, 1:], bills[:, -1]], 0, None) > eps)).sum(axis=1)
    df["total_paid"] = pays.sum(axis=1)
    df["total_billed"] = np.clip(bills, 0, None).sum(axis=1)
    df["pay_to_bill_6m"] = (df["total_paid"] / (df["total_billed"] + eps)).clip(upper=5)
    df["pay_to_limit"] = df["total_paid"] / limit
    df["pay_cv"] = pays.std(axis=1) / (pays.mean(axis=1) + eps)        # payment (in)consistency
    df["last_pay_to_limit"] = df["pay_amt1"] / limit

    # ---- 4. Balance dynamics ---------------------------------------------------------
    df["bill_trend"] = _row_slope(bills) / limit                      # balance build-up speed
    df["bill_growth_recent"] = (bills[:, 0] - bills[:, 1]) / limit
    df["bill_cv"] = bills.std(axis=1) / (np.abs(bills.mean(axis=1)) + eps)
    df["net_spend_1"] = (bills[:, 0] - (bills[:, 1] - pays[:, 0])) / limit  # new purchases + interest
    df["negative_bill_months"] = (bills < 0).sum(axis=1)

    # ---- 5. Provided ratio is very heavy-tailed: winsorise + log ---------------------
    df["PAY_TO_BILL_ratio_clip"] = df["PAY_TO_BILL_ratio"].clip(-1, 5)
    df["log_avg_bill"] = np.sign(df["AVG_Bill_amt"]) * np.log1p(df["AVG_Bill_amt"].abs())

    # ---- 6. Interaction: delinquent AND highly utilised (the classic "stressed revolver")
    df["stress_index"] = df["delay_sum"] * df["util_mean"].clip(0, 2)
    df["young"] = (df["age"] < 25).astype(int)

    df = df.replace([np.inf, -np.inf], np.nan)
    return df


def build_matrix(train: pd.DataFrame, valid: pd.DataFrame):
    """Clean + engineer both frames, one-hot encode categoricals, align columns."""
    age_median = float(train["age"].median())
    tr = engineer(clean(train, age_median))
    va = engineer(clean(valid, age_median))

    y = tr.pop(TARGET).astype(int)
    tr_ids, va_ids = tr.pop(ID_COL), va.pop(ID_COL)

    tr = pd.get_dummies(tr, columns=["education", "marriage"], prefix=["edu", "mar"], dtype=int)
    va = pd.get_dummies(va, columns=["education", "marriage"], prefix=["edu", "mar"], dtype=int)
    va = va.reindex(columns=tr.columns, fill_value=0)

    # any residual NaN -> training median (defensive; should be none)
    med = tr.median(numeric_only=True)
    tr, va = tr.fillna(med), va.fillna(med)
    return tr, y, tr_ids, va, va_ids
