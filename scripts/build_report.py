"""Build the PDF report from outputs/results.json and reports/figures/*.png.

Run the notebook first, then:  python scripts/build_report.py
"""
import json
import os

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FIG = os.path.join(ROOT, "reports", "figures")
R = json.load(open(os.path.join(ROOT, "outputs", "results.json")))
OUT_PDF = os.path.join(ROOT, "reports", f"Report_{R['enrollment']}.pdf")

ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=15, spaceBefore=10, spaceAfter=6, textColor=colors.HexColor("#1F3A5F"))
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=12, spaceBefore=8, spaceAfter=4, textColor=colors.HexColor("#1F3A5F"))
B = ParagraphStyle("B", parent=ss["BodyText"], fontSize=9.5, leading=13)
BL = ParagraphStyle("BL", parent=B, leftIndent=12, bulletIndent=2)
CAP = ParagraphStyle("CAP", parent=B, fontSize=8, textColor=colors.grey, alignment=TA_CENTER)
TITLE = ParagraphStyle("T", parent=ss["Title"], fontSize=20, leading=24, textColor=colors.HexColor("#1F3A5F"))

W = A4[0] - 3.4 * cm
story = []


def p(t, s=B):
    story.append(Paragraph(t, s))


def bullets(items):
    for it in items:
        story.append(Paragraph(it, BL, bulletText="•"))


def fig(name, caption, width=W):
    path = os.path.join(FIG, f"{name}.png")
    if not os.path.exists(path):
        return
    from reportlab.lib.utils import ImageReader
    iw, ih = ImageReader(path).getSize()
    h = width * ih / iw
    if h > 11 * cm:
        width, h = width * 11 * cm / h, 11 * cm
    story.append(KeepTogether([Image(path, width=width, height=h), Paragraph(caption, CAP), Spacer(1, 6)]))


def table(rows, header, col_w=None, fmt=None):
    data = [header] + [[(fmt or {}).get(h, lambda v: v)(r[h]) if h in r else "" for h in header] for r in rows]
    t = Table(data, colWidths=col_w, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F3A5F")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 8), ("GRID", (0, 0), (-1, -1), 0.3, colors.lightgrey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F5F9")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
    story.append(t); story.append(Spacer(1, 6))


f3 = lambda v: f"{v:.3f}"
f4 = lambda v: f"{v:.4f}"
pc = lambda v: f"{100 * v:.1f}%"
T = R["threshold"]
oof = next(r for r in R["summary"] if r["set"].startswith("Train, 5-fold"))
ins = next(r for r in R["summary"] if r["set"].startswith("Train, in-sample"))
ho = next(r for r in R["summary"] if r["set"].startswith("Hold-out"))
biz = R["business"]

# ------------------------------------------------------------------ title
p("Credit Card Behaviour Score Prediction", TITLE)
p("Using Classification and Risk-Based Techniques — Finance Club, IIT Roorkee, Open Project Summer 2025",
  ParagraphStyle("st", parent=B, alignment=TA_CENTER))
p("<b>Anant Shukla</b> &nbsp;|&nbsp; Enrollment No. <b>23113024</b>", ParagraphStyle("st2", parent=B, alignment=TA_CENTER))
story.append(Spacer(1, 10))

p("Executive summary", H1)
bullets([
    f"Built a forward-looking <b>Behaviour Score</b> that estimates each customer's probability of defaulting next month, "
    f"from {R['train_rows']:,} labelled customers (default rate {pc(R['default_rate'])}).",
    f"Final model: <b>{R['final_model']}</b>, trained on {R['n_features']} features "
    f"({R['n_engineered']} engineered: delinquency streaks, utilisation, repayment ratios, balance dynamics).",
    "Primary metric is <b>F2</b>, because a missed defaulter costs far more than a false alarm. The classification cut-off "
    f"(<b>{T:.3f}</b>) was chosen to maximise F2 on out-of-fold predictions and cross-checked with a cost curve.",
    f"Honest training performance (5-fold OOF): <b>F2 {oof['F2 (beta=2)']:.3f}</b>, recall {oof['recall']:.3f}, F1 {oof['f1']:.3f}, "
    f"accuracy {oof['accuracy']:.3f}, ROC-AUC {oof['roc_auc']:.3f}. On an untouched 20% hold-out: F2 {ho['F2 (beta=2)']:.3f}.",
    f"At this cut-off the score catches {pc(biz['tp'] / (biz['tp'] + biz['fn']))} of defaulters and "
    f"{pc(biz['exposure_caught_share'])} of the defaulted outstanding balance.",
    f"Deliverable: <i>outputs/submission_{R['enrollment']}.csv</i> with {R['valid_rows']:,} predictions "
    f"({pc(R['valid_flag_rate'])} flagged as likely defaulters).",
])

# ------------------------------------------------------------------ 1 approach
p("1. Approach and modelling strategy", H1)
bullets([
    "<b>Cleaning:</b> 126 missing ages were imputed with the training median, plus a flag. Undocumented codes (education 0/5/6, marriage 0) "
    "were mapped to 'Others'. <b>No rows were dropped</b>: negative bills and extreme pay-to-bill ratios are genuine behaviour.",
    "<b>EDA and financial analysis:</b> default rates by segment, monthly delinquency trajectories, utilisation and repayment "
    "patterns, and Weight of Evidence / Information Value.",
    "<b>Feature engineering:</b> stateless, row-wise functions in <i>src/features.py</i>, so train and validation are "
    "transformed identically and there is no leakage.",
    "<b>Validation protocol:</b> a stratified 80/20 split held out 20% for a final check. All model selection, imbalance comparison "
    "and tuning used 5-fold stratified CV on the 80%, with resampling done <i>inside</i> the folds.",
    "<b>Models compared:</b> Logistic Regression, Decision Tree, Random Forest, XGBoost and LightGBM. The two boosters were tuned "
    "(randomised search, PR-AUC objective), and a blend of both with the logistic model was also tested. The final recipe was "
    "picked by a rule fixed in advance: best average of OOF F2 and hold-out F2.",
    "<b>Threshold:</b> F2-optimal on out-of-fold probabilities, checked for stability by bootstrap and compared with a 5:1 cost "
    "curve. It was then re-derived on 100% of the data for the production model.",
])

# ------------------------------------------------------------------ 2 EDA
p("2. EDA findings", H1)
fig("01_target_limit_age", "Figure 1 - Class balance (about 19% default) and distributions of credit limit and age by outcome.")
fig("03_limit_deciles", "Figure 2 - Default rate falls steadily as the credit limit rises.")
fig("02_demographics", "Figure 3 - Demographic effects are modest compared with behavioural ones.")
bullets([
    "The data is imbalanced, with about 4.3 non-defaulters per defaulter, so accuracy alone is misleading: an all-zero model scores 81%.",
    "Credit limit has a strong, monotone relationship with default. The lowest-limit decile defaults about 3x as often as the highest, "
    "because the limit already encodes the bank's view of affordability.",
    "Demographic gaps are small. Women default at 20.9% vs 17.8% for men, graduate-school customers at 16% vs about 21% "
    "for other education levels, and married customers at 20.4% vs 17.9% for single. Age is U-shaped: riskiest at 21-25 and over 45.",
    "Bill amounts across months are highly correlated (Spearman 0.8-0.95), so ratios to the limit or to the prior bill carry the signal.",
])
fig("08_correlation", "Figure 4 - Spearman correlations: repayment-status columns correlate most with the target.", width=W * 0.75)

# ------------------------------------------------------------------ 3 Financial insights
p("3. Financial insights: what drives default and why", H1)
fig("04_pay_status", "Figure 5 - Default rate by most-recent repayment status, and share of customers delinquent each month.")
bullets([
    "<b>Overdue payments.</b> Customers who are current (status -2, -1 or 0) default 11-15% of the time. One month late gives 30%, "
    "and at <b>2-3 months late 65-72% default</b>. Among defaulters, the share delinquent rises from about 25% six months back to over 50% in the "
    "latest month: arrears build up before default.",
    "<b>Delinquency streaks.</b> Consecutive late months up to today rank-order risk: 0 months gives 12%, 1 month 35%, 3 months 52%, "
    "and 6 months 67%. Arrears that keep rolling forward mean the customer cannot catch up.",
    "<b>Repayment consistency.</b> Customers repaying under 5% of the previous bill (minimum payers) default at 25%, against about 14% "
    "for those repaying 20% or more.",
    "<b>Credit utilisation.</b> Risk rises from 13% at 10-30% utilisation to 29-31% at 90% and above, where no headroom is left to absorb a shock. "
    "Defaulters' median utilisation is roughly twice that of non-defaulters, and it is rising.",
    "<b>Interaction.</b> Delinquency dominates, and utilisation adds on top. For customers with 1-2 late months, default rises from 25% at low "
    "utilisation to 35% at high utilisation, while customers who have never been late stay at about 10%.",
])
fig("05_streaks_repayment", "Figure 6 - Default rate vs current delinquency streak, number of late months, and share of bill repaid.")
fig("06_utilisation", "Figure 7 - Default rate rises with average utilisation; defaulters carry persistently higher utilisation.")
fig("07_util_x_delinq", "Figure 8 - Utilisation x delinquency interaction.", width=W * 0.6)

p("Information Value (top raw variables)", H2)
table([{"variable": k, "IV": v} for k, v in R["iv_raw"].items()], ["variable", "IV"], [5 * cm, 2.5 * cm], {"IV": f3})
p("IV above 0.3 counts as a strong predictor. Only the repayment-status columns qualify among the raw variables, and engineered "
  "features such as delinquency depth and streaks reach comparable or higher IV (Figure 9).")

# ------------------------------------------------------------------ 4 Feature engineering
p("4. Feature engineering", H1)
fe_rows = [
    ["Delinquency", "months late, current/longest streak, max delay (6m, 3m), total arrears, status trend, 60+ dpd flag, cured flag"],
    ["Usage type", "months paid in full (transactor), revolving months, dormant (no-use) months"],
    ["Utilisation", "bill/limit per month, mean, max, trend (slope), months > 80% / > 100%, headroom"],
    ["Repayment", "pay_amt(m) / Bill_amt(m+1) per month (timing-correct), mean/min, minimum-payer and zero-payment months, "
                  "6m pay-to-bill, payment / limit, payment CV"],
    ["Balance dynamics", "bill trend, recent growth, net new spend, bill volatility, credit-balance months"],
    ["Transforms", "stress index = arrears x utilisation, log limit, signed-log average bill, winsorised pay-to-bill ratio, age flags"],
]
t = Table([["Family", "Features and rationale"]] + [[a, Paragraph(b, B)] for a, b in fe_rows], colWidths=[3 * cm, W - 3 * cm])
t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F3A5F")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                       ("FONTSIZE", (0, 0), (-1, -1), 8.5), ("GRID", (0, 0), (-1, -1), 0.3, colors.lightgrey),
                       ("VALIGN", (0, 0), (-1, -1), "TOP")]))
story.append(t); story.append(Spacer(1, 6))
fig("09_information_value", "Figure 9 - Information Value: engineered (red) vs raw (blue) features.", width=W * 0.75)
p("Ablation (5-fold OOF on the model-development split):", B)
table(R["fe_ablation"], ["model", "features", "best_F2", "ROC_AUC", "PR_AUC"], None,
      {"best_F2": f4, "ROC_AUC": f4, "PR_AUC": f4})

# ------------------------------------------------------------------ 5 imbalance
p("5. Class imbalance", H1)
table(R["imbalance"], ["model", "strategy", "best_F2", "threshold", "recall", "precision", "ROC_AUC", "PR_AUC", "Brier"], None,
      {k: f4 for k in ["best_F2", "recall", "precision", "ROC_AUC", "PR_AUC", "Brier"]} | {"threshold": f3})
fig("10_imbalance", "Figure 10 - Imbalance strategies: F2 after threshold tuning and probability calibration.")
p("After threshold tuning, all strategies reach similar F2: re-weighting and resampling mainly shift probabilities, and a lower "
  "threshold achieves the same shift. SMOTE lowers LightGBM's PR-AUC and F2, because interpolated synthetic defaulters blur the "
  "discrete repayment-status patterns. Undersampling discards about 75% of good customers and loses precision. <b>Class weighting</b> "
  "was chosen: it keeps every real observation, creates no synthetic customers, and gives the best (LR) or tied-best (LightGBM) F2. "
  "The trade-off is calibration. The unweighted model has the best Brier score, so weighted probabilities should be recalibrated "
  "before they are used for expected-loss calculations.")

# ------------------------------------------------------------------ 6 model comparison
p("6. Model comparison and final selection", H1)
table(R["model_comparison"], ["model", "threshold", "accuracy", "precision", "recall", "f1", "f2", "roc_auc", "pr_auc"], None,
      {k: f4 for k in ["accuracy", "precision", "recall", "f1", "f2", "roc_auc", "pr_auc"]} | {"threshold": f3})
fig("11_model_comparison", "Figure 11 - ROC, precision-recall and F2-vs-threshold curves (out-of-fold).")
p("Tuned models and blend (5-fold OOF on the 80% split):", H2)
table(R["tuned_comparison"], ["model", "threshold", "accuracy", "precision", "recall", "f1", "f2", "roc_auc", "pr_auc"], None,
      {k: f4 for k in ["accuracy", "precision", "recall", "f1", "f2", "roc_auc", "pr_auc"]} | {"threshold": f3})
p("Hold-out 20% (fit on 80%, threshold taken from OOF; 'oracle' = best threshold chosen with hindsight):", H2)
table(R["holdout"], ["model", "threshold", "accuracy", "recall", "f1", "f2", "roc_auc", "hold-out best F2 (oracle)"], None,
      {k: f4 for k in ["accuracy", "recall", "f1", "f2", "roc_auc", "hold-out best F2 (oracle)"]} | {"threshold": f3})
p(f"<b>Selected: {R['final_model']}.</b> It was chosen by a rule fixed in advance (best average of OOF F2 and hold-out F2). It ties "
  "the blend on OOF F2 and is best on the hold-out set. The tuned configuration is shallow (depth 4) and strongly regularised, which "
  "suits noisy behavioural data. Gradient boosting captures the non-linear jump at 2+ months of delay and the utilisation x "
  "delinquency interaction. The blend and LightGBM are within sampling noise, so the single model is preferred for simplicity. "
  "The class-weighted Logistic Regression, about 0.01 F2 behind and fully transparent, is kept as the challenger. The single Decision "
  "Tree is the weakest. For XGBoost, the OOF-chosen threshold matches the hold-out oracle, so threshold selection does not overfit.")

# ------------------------------------------------------------------ 7 evaluation methodology
p("7. Evaluation methodology", H1)
bullets([
    "<b>F2 (primary).</b> It weights recall 4x as much as precision. A missed defaulter costs the outstanding balance times "
    "loss-given-default, while a false alarm costs an outreach call or a deferred limit increase. F2 is also the competition metric.",
    "<b>Recall.</b> The share of next-month defaulters caught in advance: the early-warning coverage.",
    "<b>PR-AUC and ROC-AUC.</b> Threshold-free ranking quality. PR-AUC focuses on the minority class and was the tuning objective.",
    "<b>Accuracy and F1</b> are reported for completeness. Accuracy is dominated by the majority class, and F1 treats both errors "
    "equally, which does not match credit economics.",
    "<b>Brier score</b> measures calibration, which matters if the probability feeds expected-loss or provisioning.",
])

# ------------------------------------------------------------------ 8 metrics on train
p("8. Metrics on the training dataset", H1)
table(R["summary"], ["set", "threshold", "accuracy", "precision", "recall", "f1", "F2 (beta=2)", "roc_auc", "pr_auc"],
      [5.2 * cm] + [1.5 * cm] * 8, {k: f4 for k in ["accuracy", "precision", "recall", "f1", "F2 (beta=2)", "roc_auc", "pr_auc"]} | {"threshold": f3})
p("The 5-fold OOF row is the honest estimate, since each customer is scored by a model that never saw them. The in-sample row is "
  "optimistic because the boosters partly memorise their training rows. The hold-out row confirms that the OOF estimate generalises.")
fig("13_confusion", "Figure 12 - Confusion matrices on the training data at the chosen cut-off.", width=W * 0.8)

# ------------------------------------------------------------------ 9 threshold
p("9. Choosing the classification cut-off", H1)
fig("12_threshold", "Figure 13 - Precision / recall / F1 / F2 / flag rate vs threshold, and expected cost with FN = 5 x FP.")
bullets([
    f"The threshold <b>{T:.3f}</b> maximises F2 on full-training out-of-fold predictions, so it is never tuned on the rows it scores.",
    f"A bootstrap 90% interval for the optimum is [{R['threshold_boot_ci'][0]:.3f}, {R['threshold_boot_ci'][1]:.3f}]. The F2 curve is "
    "a flat plateau, so the choice is robust.",
    f"A cost model with a false negative at 5x the cost of a false positive is minimised at {R['cost_optimal_threshold']:.3f}. That is close "
    "to the F2 choice, on a flat part of the cost curve, so the F2 choice is economically sensible. F2 is slightly more recall-hungry, "
    f"matching the brief. The F1-optimal cut-off ({R['f1_optimal_threshold']:.2f}) would suit only a bank that weights false alarms as "
    "heavily as missed defaults.",
    "The default 0.5 is far too conservative for a recall-first objective.",
    "<b>Risk appetite:</b> lower the threshold in a downturn (more recall); raise it towards the F1 point for a growth strategy.",
])

# ------------------------------------------------------------------ 10 explainability
p("10. Explainability", H1)
fig("14_shap_summary", f"Figure 14 - SHAP summary for the final model ({R['final_model']}).", width=W * 0.7)
fig("15_shap_dependence", "Figure 15 - SHAP dependence for current status, utilisation and repayment ratio.")
table([{"feature": k, "mean |SHAP|": v} for k, v in R["shap_top"].items()], ["feature", "mean |SHAP|"], [6 * cm, 3 * cm],
      {"mean |SHAP|": f4})
p("Recent arrears depth dominates: the engineered worst-status-in-3-months feature ranks first, then pay_0 and the delinquency counts. "
  "Next comes headroom (limit minus balance, combining limit and utilisation), followed by repayment amounts and balance growth. "
  "Demographics contribute little, so the score is behaviour-driven, which supports fairness.")

# ------------------------------------------------------------------ 11 business
p("11. Business implications", H1)
fig("16_score_bands", "Figure 16 - Behaviour score deciles (600 points at 19:1 odds, 40 points to double the odds). D1 = riskiest.")
table(R["bands"], ["band", "score_min", "score_max", "customers", "default_rate", "share_of_all_defaults", "cum_defaults_captured"],
      None, {"default_rate": pc, "share_of_all_defaults": pc, "cum_defaults_captured": pc})
bullets([
    f"<b>False negatives</b> ({biz['fn']:,} OOF): defaulters the bank does not see coming. The full balance is at risk, along with "
    "collection costs and provisioning. Minimising these is the priority.",
    f"<b>False positives</b> ({biz['fp']:,} OOF, {pc(biz['fp'] / (biz['fp'] + biz['tn']))} of good customers) are the price. Actions on a flag "
    "should be graduated and low-friction: reminders, autopay nudges, pausing limit increases. A blunt limit cut that could drive "
    "good customers away should be avoided.",
    "<b>Suggested policy:</b> D1-D2 get collections outreach, a limit freeze or reduction of unused limit, and a restructuring offer. "
    "Other flagged customers get reminders and closer monitoring. Unflagged customers carry on as usual and stay eligible for limit increases.",
    "<b>Governance:</b> monitor the score's PSI and band default rates every month, keep the logistic model as a transparent challenger, "
    "and recalibrate on drift.",
])

# ------------------------------------------------------------------ 12 summary
p("12. Summary of findings and key learnings", H1)
bullets([
    "Default is a <b>behavioural</b> phenomenon. Current and persistent delinquency, low repayment of the previous bill and high "
    "utilisation explain most of the risk. Demographics explain little.",
    "Timing-correct, ratio-based features (payment vs the bill it settles, bill vs limit) add real signal, especially for "
    "interpretable linear models.",
    "With a tuned threshold, the choice of imbalance technique matters less than often assumed. Calibration and data integrity "
    "should decide it, and SMOTE is not a free lunch.",
    "Threshold choice is a business decision. Choosing it on out-of-fold data and verifying it on a hold-out set avoids optimistic leakage.",
    "A shallow, regularised gradient-boosting model gives the best F2. A feature-engineered logistic regression comes within about 0.01, "
    "a useful reminder that domain features can close most of the gap to complex models.",
])
p("<b>Reproducibility:</b> <i>pip install -r requirements.txt</i>, execute <i>notebooks/Credit_Behaviour_Score.ipynb</i>, "
  "then run <i>python scripts/build_report.py</i>. All randomness is seeded (42).", B)

doc = SimpleDocTemplate(OUT_PDF, pagesize=A4, leftMargin=1.7 * cm, rightMargin=1.7 * cm, topMargin=1.5 * cm, bottomMargin=1.5 * cm,
                        title="Credit Card Behaviour Score - Report", author="Anant Shukla")


def footer(c, d):
    c.saveState(); c.setFont("Helvetica", 7.5); c.setFillColor(colors.grey)
    c.drawString(1.7 * cm, 0.9 * cm, "Finance Club IIT Roorkee - Credit Card Behaviour Score - 23113024")
    c.drawRightString(A4[0] - 1.7 * cm, 0.9 * cm, f"Page {d.page}"); c.restoreState()


doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("wrote", OUT_PDF)
