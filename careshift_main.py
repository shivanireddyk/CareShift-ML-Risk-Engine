"""
=============================================================================
CareShift: ML-Powered Caregiver-Patient Compatibility &
           Care Continuity Risk Engine
=============================================================================
Author  : Shivani Krishnama
Platform: CareYaya Health Technologies — Data Science Internship Project
Tools   : Python, Pandas, NumPy, scikit-learn, XGBoost, SHAP, Matplotlib, Seaborn
Data    : Fully synthetic, HIPAA-safe, statistically realistic simulation

PROBLEM STATEMENT
-----------------
CareYaya matches 50,000+ student caregivers with elderly patients for
in-home care. Two costly failures occur:
  1. Match collapse — a caregiver-patient pair dissolves within 30 days
     (wasted onboarding, family distress, supply drain)
  2. Patient deterioration — a patient's care needs escalate but go
     undetected until a hospital readmission event

SOLUTION
--------
CareShift is a two-module risk engine:
  Module A — Match Compatibility Predictor  (binary classifier)
             Predicts probability of early match failure before
             assignment is confirmed.
  Module B — Patient Care-Escalation Risk Scorer  (multi-class)
             Flags patients as LOW / MEDIUM / HIGH risk of needing
             escalated care in the next 30 days using longitudinal
             session signals.

Both models are explained with SHAP so care coordinators understand
*why* a match is flagged — not just a black-box score.
=============================================================================
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve, ConfusionMatrixDisplay,
                             precision_recall_curve, average_precision_score)
from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance
import xgboost as xgb
import shap
import os

np.random.seed(42)
OUTPUT_DIR = "Outputs."
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 70)
print("  CareShift — CareYaya ML Risk Engine")
print("=" * 70)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1 — SYNTHETIC DATA GENERATION
# ─────────────────────────────────────────────────────────────────────────────
print("\n[1/6]  Generating synthetic caregiver-patient dataset …")

N = 3000  # number of caregiver-patient match records

def generate_careshift_data(n=N):
    """
    Simulate realistic CareYaya platform data.
    All distributions grounded in home-care literature & CareYaya press data.
    """
    rng = np.random.default_rng(42)

    # ── Caregiver features ──────────────────────────────────────────────────
    cg_major = rng.choice(
        ["Nursing", "Pre-Med", "Public Health", "Social Work", "Biology", "Other"],
        size=n, p=[0.30, 0.22, 0.18, 0.12, 0.10, 0.08]
    )
    cg_year   = rng.choice([1, 2, 3, 4, 5], n, p=[0.10, 0.22, 0.28, 0.25, 0.15])
    cg_prior_matches   = rng.integers(0, 18, n)
    cg_avg_rating      = rng.normal(4.3, 0.45, n).clip(1, 5)
    cg_response_hrs    = rng.exponential(3.5, n).clip(0.5, 48)   # hrs to respond
    cg_cancellation_rate = rng.beta(1.5, 10, n)                   # 0–1
    cg_background_clear  = rng.choice([1, 0], n, p=[0.94, 0.06])
    cg_hours_avail_wk    = rng.choice([5, 10, 15, 20, 25, 30], n,
                                      p=[0.10, 0.22, 0.28, 0.20, 0.12, 0.08])

    # ── Patient / family features ────────────────────────────────────────────
    pt_age             = rng.integers(62, 96, n)
    pt_adl_score       = rng.integers(0, 7, n)          # Activities of Daily Living (0=independent, 6=fully dependent)
    pt_cognitive_score = rng.integers(0, 30, n)         # MMSE proxy (30=intact, <24=impairment)
    pt_num_conditions  = rng.integers(1, 7, n)
    pt_prev_caregivers = rng.integers(0, 9, n)          # number of previous caregivers
    pt_family_rating   = rng.normal(4.1, 0.55, n).clip(1, 5)
    pt_care_hrs_wk     = rng.choice([5, 10, 15, 20, 30, 40], n,
                                    p=[0.12, 0.25, 0.28, 0.18, 0.11, 0.06])
    pt_location_type   = rng.choice(["urban", "suburban", "rural"], n,
                                    p=[0.45, 0.38, 0.17])

    # ── Match-level features ─────────────────────────────────────────────────
    care_type = rng.choice(
        ["Companionship", "Personal Care", "Memory Care", "Skilled Assist"],
        n, p=[0.35, 0.30, 0.22, 0.13]
    )
    specialty_match   = rng.choice([1, 0], n, p=[0.55, 0.45])   # caregiver specialty matches patient need
    distance_miles    = rng.exponential(8, n).clip(0.5, 45)
    schedule_overlap  = rng.uniform(0.3, 1.0, n)                 # 0–1 overlap score
    trial_session_rating = rng.normal(4.0, 0.7, n).clip(1, 5)   # first session rating

    # ── Session longitudinal features (last 30 days) ─────────────────────────
    session_frequency   = rng.integers(1, 14, n)        # sessions in last 30d
    avg_session_duration = rng.normal(3.2, 0.9, n).clip(0.5, 8)   # hours
    session_cancel_count = rng.integers(0, 5, n)
    mood_score_trend     = rng.normal(0, 0.8, n)        # +ve = improving, -ve = worsening
    mobility_change      = rng.normal(0, 0.5, n)        # +ve = better, -ve = worse
    medication_adherence = rng.beta(7, 2, n)             # 0–1

    # ─── Label Engineering ───────────────────────────────────────────────────
    # MODULE A: Match Failure (1 = failed within 30 days)
    failure_logit = (
        -0.3                                         # intercept → ~35% base failure rate
        - 1.2 * (cg_avg_rating - 4.3)               # normalised
        - 1.0 * (trial_session_rating - 4.0)
        + 2.0 * cg_cancellation_rate
        + 0.6 * (pt_prev_caregivers / 8)
        - 1.5 * (schedule_overlap - 0.65)
        - 0.8 * specialty_match
        + 0.5 * (distance_miles / 45)
        - 0.5 * (pt_family_rating - 4.1)
        + rng.normal(0, 0.5, n)
    )
    failure_prob = 1 / (1 + np.exp(-failure_logit))
    match_failure = (failure_prob > 0.50).astype(int)

    # MODULE B: Care Escalation Risk (0=Low, 1=Medium, 2=High)
    escalation_score = (
        + 0.5 * (pt_adl_score / 6)
        + 0.4 * (1 - pt_cognitive_score / 30)
        + 0.3 * (pt_num_conditions / 6)
        + 0.4 * (-mood_score_trend)
        + 0.3 * (-mobility_change)
        + 0.2 * (session_cancel_count / 4)
        + 0.2 * (1 - medication_adherence)
        - 0.3 * (session_frequency / 13)
        + rng.normal(0, 0.3, n)
    )
    escalation_risk = pd.cut(
        escalation_score,
        bins=[-np.inf, 0.25, 0.65, np.inf],
        labels=[0, 1, 2]
    ).astype(int)

    df = pd.DataFrame({
        # Caregiver
        "cg_major": cg_major,
        "cg_year": cg_year,
        "cg_prior_matches": cg_prior_matches,
        "cg_avg_rating": cg_avg_rating.round(2),
        "cg_response_hrs": cg_response_hrs.round(1),
        "cg_cancellation_rate": cg_cancellation_rate.round(3),
        "cg_background_clear": cg_background_clear,
        "cg_hours_avail_wk": cg_hours_avail_wk,
        # Patient
        "pt_age": pt_age,
        "pt_adl_score": pt_adl_score,
        "pt_cognitive_score": pt_cognitive_score,
        "pt_num_conditions": pt_num_conditions,
        "pt_prev_caregivers": pt_prev_caregivers,
        "pt_family_rating": pt_family_rating.round(2),
        "pt_care_hrs_wk": pt_care_hrs_wk,
        "pt_location_type": pt_location_type,
        # Match
        "care_type": care_type,
        "specialty_match": specialty_match,
        "distance_miles": distance_miles.round(1),
        "schedule_overlap": schedule_overlap.round(2),
        "trial_session_rating": trial_session_rating.round(2),
        # Session signals
        "session_frequency": session_frequency,
        "avg_session_duration": avg_session_duration.round(2),
        "session_cancel_count": session_cancel_count,
        "mood_score_trend": mood_score_trend.round(3),
        "mobility_change": mobility_change.round(3),
        "medication_adherence": medication_adherence.round(3),
        # Targets
        "match_failure": match_failure,
        "escalation_risk": escalation_risk,
    })
    return df

df = generate_careshift_data()
print(f"   Dataset shape : {df.shape}")
print(f"   Match failures: {df['match_failure'].mean()*100:.1f}%")
print(f"   Escalation dist: {df['escalation_risk'].value_counts().sort_index().to_dict()}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2 — EXPLORATORY DATA ANALYSIS  (saved as Figure 1)
# ─────────────────────────────────────────────────────────────────────────────
print("\n[2/6]  Exploratory Data Analysis …")

fig, axes = plt.subplots(2, 3, figsize=(17, 10))
fig.suptitle("CareShift — Exploratory Data Analysis\nCareYaya Synthetic Dataset  (n=3,000)",
             fontsize=15, fontweight="bold", y=1.01)

# 1. Match failure by caregiver major
ax = axes[0, 0]
fail_by_major = df.groupby("cg_major")["match_failure"].mean().sort_values()
bars = ax.barh(fail_by_major.index, fail_by_major.values * 100,
               color=sns.color_palette("RdYlGn_r", len(fail_by_major)))
ax.set_xlabel("Match Failure Rate (%)")
ax.set_title("Match Failure Rate by Caregiver Major")
ax.axvline(df["match_failure"].mean() * 100, color="navy", ls="--", lw=1.5, label="Overall avg")
ax.legend(fontsize=8)

# 2. ADL score vs escalation risk
ax = axes[0, 1]
risk_labels = {0: "Low", 1: "Medium", 2: "High"}
for r, lbl in risk_labels.items():
    subset = df[df["escalation_risk"] == r]["pt_adl_score"]
    ax.hist(subset, bins=7, alpha=0.6, label=lbl)
ax.set_xlabel("ADL Score (0=Independent → 6=Dependent)")
ax.set_title("Patient ADL Score by Escalation Risk")
ax.legend()

# 3. Schedule overlap vs trial session rating coloured by failure
ax = axes[0, 2]
colors = df["match_failure"].map({0: "#2ecc71", 1: "#e74c3c"})
sc = ax.scatter(df["schedule_overlap"], df["trial_session_rating"],
                c=colors, alpha=0.25, s=12)
ax.set_xlabel("Schedule Overlap Score")
ax.set_ylabel("Trial Session Rating")
ax.set_title("Match Features vs Failure Outcome")
from matplotlib.patches import Patch
legend_els = [Patch(fc="#2ecc71", label="No Failure"),
              Patch(fc="#e74c3c", label="Failure")]
ax.legend(handles=legend_els, fontsize=9)

# 4. Mood trend by escalation risk (box)
ax = axes[1, 0]
df["risk_label"] = df["escalation_risk"].map(risk_labels)
order = ["Low", "Medium", "High"]
sns.boxplot(data=df, x="risk_label", y="mood_score_trend", order=order,
            palette=["#2ecc71", "#f39c12", "#e74c3c"], ax=ax)
ax.axhline(0, color="black", ls="--", lw=0.8)
ax.set_title("Mood Score Trend by Escalation Risk")
ax.set_xlabel("Escalation Risk Level")
ax.set_ylabel("Mood Score Trend (+ = Improving)")

# 5. Caregiver avg rating distribution by failure
ax = axes[1, 1]
for fail, lbl, col in [(0, "No Failure", "#2ecc71"), (1, "Failure", "#e74c3c")]:
    ax.hist(df[df["match_failure"] == fail]["cg_avg_rating"],
            bins=20, alpha=0.65, label=lbl, color=col, density=True)
ax.set_xlabel("Caregiver Average Rating")
ax.set_title("Caregiver Rating Distribution by Match Outcome")
ax.legend()

# 6. Correlation heatmap (numeric only)
ax = axes[1, 2]
num_cols = ["cg_avg_rating", "cg_cancellation_rate", "schedule_overlap",
            "trial_session_rating", "pt_adl_score", "pt_cognitive_score",
            "mood_score_trend", "medication_adherence", "match_failure"]
corr = df[num_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
            ax=ax, cbar_kws={"shrink": 0.7}, annot_kws={"size": 7})
ax.set_title("Feature Correlation Heatmap")
ax.tick_params(axis="x", rotation=45, labelsize=7)
ax.tick_params(axis="y", rotation=0, labelsize=7)

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig1_eda.png", dpi=150, bbox_inches="tight")
plt.close()
print("   ✓  fig1_eda.png saved")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3 — MODULE A: MATCH FAILURE PREDICTOR
# ─────────────────────────────────────────────────────────────────────────────
print("\n[3/6]  Module A — Match Failure Prediction …")

# Feature prep
le_major    = LabelEncoder()
le_loc      = LabelEncoder()
le_care     = LabelEncoder()
df["cg_major_enc"]       = le_major.fit_transform(df["cg_major"])
df["pt_location_enc"]    = le_loc.fit_transform(df["pt_location_type"])
df["care_type_enc"]      = le_care.fit_transform(df["care_type"])

MODULE_A_FEATURES = [
    "cg_major_enc", "cg_year", "cg_prior_matches", "cg_avg_rating",
    "cg_response_hrs", "cg_cancellation_rate", "cg_background_clear",
    "cg_hours_avail_wk", "pt_age", "pt_adl_score", "pt_cognitive_score",
    "pt_num_conditions", "pt_prev_caregivers", "pt_family_rating",
    "pt_care_hrs_wk", "pt_location_enc", "care_type_enc",
    "specialty_match", "distance_miles", "schedule_overlap",
    "trial_session_rating"
]

X_a = df[MODULE_A_FEATURES]
y_a = df["match_failure"]

X_train_a, X_test_a, y_train_a, y_test_a = train_test_split(
    X_a, y_a, test_size=0.20, random_state=42, stratify=y_a
)

# ── XGBoost (primary model) ──────────────────────────────────────────────────
xgb_a = xgb.XGBClassifier(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    use_label_encoder=False,
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1
)
xgb_a.fit(X_train_a, y_train_a,
          eval_set=[(X_test_a, y_test_a)], verbose=False)

y_pred_a  = xgb_a.predict(X_test_a)
y_proba_a = xgb_a.predict_proba(X_test_a)[:, 1]

auc_a  = roc_auc_score(y_test_a, y_proba_a)
ap_a   = average_precision_score(y_test_a, y_proba_a)
print(f"   Module A  AUC-ROC = {auc_a:.4f}  |  Avg Precision = {ap_a:.4f}")

# ── Baseline logistic regression for comparison ──────────────────────────────
scaler_a = StandardScaler()
lr_a = LogisticRegression(max_iter=1000, random_state=42)
lr_a.fit(scaler_a.fit_transform(X_train_a), y_train_a)
lr_proba_a = lr_a.predict_proba(scaler_a.transform(X_test_a))[:, 1]
auc_lr_a   = roc_auc_score(y_test_a, lr_proba_a)
print(f"   Baseline LR AUC   = {auc_lr_a:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4 — MODULE B: CARE ESCALATION RISK SCORER
# ─────────────────────────────────────────────────────────────────────────────
print("\n[4/6]  Module B — Care Escalation Risk Scoring …")

MODULE_B_FEATURES = [
    "pt_age", "pt_adl_score", "pt_cognitive_score", "pt_num_conditions",
    "pt_prev_caregivers", "pt_family_rating", "pt_care_hrs_wk",
    "pt_location_enc", "session_frequency", "avg_session_duration",
    "session_cancel_count", "mood_score_trend", "mobility_change",
    "medication_adherence"
]

X_b = df[MODULE_B_FEATURES]
y_b = df["escalation_risk"]

X_train_b, X_test_b, y_train_b, y_test_b = train_test_split(
    X_b, y_b, test_size=0.20, random_state=42, stratify=y_b
)

xgb_b = xgb.XGBClassifier(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    use_label_encoder=False,
    eval_metric="mlogloss",
    random_state=42,
    objective="multi:softprob",
    num_class=3,
    n_jobs=-1
)
xgb_b.fit(X_train_b, y_train_b,
          eval_set=[(X_test_b, y_test_b)], verbose=False)

y_pred_b  = xgb_b.predict(X_test_b)
y_proba_b = xgb_b.predict_proba(X_test_b)

auc_b = roc_auc_score(y_test_b, y_proba_b, multi_class="ovr", average="macro")
print(f"   Module B  AUC-ROC (macro OvR) = {auc_b:.4f}")
print(f"\n   Module B — Classification Report:\n")
print(classification_report(y_test_b, y_pred_b,
                             target_names=["Low", "Medium", "High"]))

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5 — PERFORMANCE DASHBOARD  (Figure 2)
# ─────────────────────────────────────────────────────────────────────────────
print("\n[5/6]  Building performance dashboard …")

fig = plt.figure(figsize=(18, 12))
fig.suptitle("CareShift — Model Performance Dashboard",
             fontsize=16, fontweight="bold")
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.38, wspace=0.32)

# ── 1. ROC Curve — Module A ──────────────────────────────────────────────────
ax1 = fig.add_subplot(gs[0, 0])
fpr_xgb, tpr_xgb, _ = roc_curve(y_test_a, y_proba_a)
fpr_lr,  tpr_lr,  _ = roc_curve(y_test_a, lr_proba_a)
ax1.plot(fpr_xgb, tpr_xgb, color="#2980b9", lw=2,
         label=f"XGBoost (AUC={auc_a:.3f})")
ax1.plot(fpr_lr,  tpr_lr,  color="#95a5a6", lw=2, ls="--",
         label=f"Logistic Reg (AUC={auc_lr_a:.3f})")
ax1.plot([0,1],[0,1], "k:", lw=1)
ax1.set_title("Module A — ROC Curve\n(Match Failure Prediction)")
ax1.set_xlabel("False Positive Rate"); ax1.set_ylabel("True Positive Rate")
ax1.legend(fontsize=9)

# ── 2. Precision-Recall — Module A ──────────────────────────────────────────
ax2 = fig.add_subplot(gs[0, 1])
prec, rec, _ = precision_recall_curve(y_test_a, y_proba_a)
ax2.plot(rec, prec, color="#e74c3c", lw=2, label=f"AP={ap_a:.3f}")
ax2.axhline(y_test_a.mean(), color="gray", ls="--", lw=1,
            label=f"Baseline ({y_test_a.mean():.2f})")
ax2.set_title("Module A — Precision-Recall Curve")
ax2.set_xlabel("Recall"); ax2.set_ylabel("Precision")
ax2.legend(fontsize=9)

# ── 3. Confusion Matrix — Module A ──────────────────────────────────────────
ax3 = fig.add_subplot(gs[0, 2])
cm_a = confusion_matrix(y_test_a, y_pred_a)
disp = ConfusionMatrixDisplay(cm_a, display_labels=["No Failure", "Failure"])
disp.plot(ax=ax3, colorbar=False, cmap="Blues")
ax3.set_title("Module A — Confusion Matrix")

# ── 4. Confusion Matrix — Module B ──────────────────────────────────────────
ax4 = fig.add_subplot(gs[1, 0])
cm_b = confusion_matrix(y_test_b, y_pred_b)
disp_b = ConfusionMatrixDisplay(cm_b, display_labels=["Low", "Medium", "High"])
disp_b.plot(ax=ax4, colorbar=False, cmap="Purples")
ax4.set_title(f"Module B — Confusion Matrix\n(AUC macro={auc_b:.3f})")

# ── 5. Feature Importance — Module A (top 12) ────────────────────────────────
ax5 = fig.add_subplot(gs[1, 1])
fi_a = pd.Series(xgb_a.feature_importances_, index=MODULE_A_FEATURES)
fi_a.nlargest(12).sort_values().plot.barh(ax=ax5, color="#3498db")
ax5.set_title("Module A — Top 12 Feature Importances\n(XGBoost gain)")
ax5.set_xlabel("Importance Score")

# ── 6. Feature Importance — Module B (top 12) ────────────────────────────────
ax6 = fig.add_subplot(gs[1, 2])
fi_b = pd.Series(xgb_b.feature_importances_, index=MODULE_B_FEATURES)
fi_b.nlargest(12).sort_values().plot.barh(ax=ax6, color="#9b59b6")
ax6.set_title("Module B — Top 12 Feature Importances\n(XGBoost gain)")
ax6.set_xlabel("Importance Score")

plt.savefig(f"{OUTPUT_DIR}/fig2_model_performance.png", dpi=150, bbox_inches="tight")
plt.close()
print("   ✓  fig2_model_performance.png saved")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6 — SHAP EXPLAINABILITY (Figure 3)
# ─────────────────────────────────────────────────────────────────────────────
print("\n[6/6]  SHAP Explainability …")

# Module A SHAP
explainer_a = shap.TreeExplainer(xgb_a)
shap_vals_a = explainer_a(X_test_a)

fig, axes = plt.subplots(1, 2, figsize=(18, 7))
fig.suptitle("CareShift — SHAP Feature Explainability",
             fontsize=15, fontweight="bold")

plt.sca(axes[0])
shap.summary_plot(shap_vals_a, X_test_a, plot_type="dot",
                  feature_names=MODULE_A_FEATURES, show=False,
                  max_display=12, plot_size=None)
axes[0].set_title("Module A — SHAP Beeswarm\n(Match Failure Predictor)",
                  fontsize=11, pad=10)

# Module B SHAP (class 2 = High Risk)
explainer_b = shap.TreeExplainer(xgb_b)
shap_vals_b = explainer_b(X_test_b)

plt.sca(axes[1])
shap.summary_plot(shap_vals_b[:, :, 2], X_test_b, plot_type="dot",
                  feature_names=MODULE_B_FEATURES, show=False,
                  max_display=12, plot_size=None)
axes[1].set_title("Module B — SHAP Beeswarm\n(High Care-Escalation Risk)",
                  fontsize=11, pad=10)

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig3_shap_explainability.png", dpi=150, bbox_inches="tight")
plt.close()
print("   ✓  fig3_shap_explainability.png saved")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 7 — CARESHIFT LIVE INFERENCE DEMO
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("  CareShift — Live Inference Demo")
print("=" * 70)

def encode_major(val):
    try:    return le_major.transform([val])[0]
    except: return le_major.transform(["Other"])[0]

def encode_loc(val):
    try:    return le_loc.transform([val])[0]
    except: return le_loc.transform(["urban"])[0]

def encode_care(val):
    try:    return le_care.transform([val])[0]
    except: return le_care.transform(["Companionship"])[0]

def predict_match(profile: dict) -> dict:
    row = [
        encode_major(profile.get("cg_major", "Nursing")),
        profile.get("cg_year", 3),
        profile.get("cg_prior_matches", 5),
        profile.get("cg_avg_rating", 4.5),
        profile.get("cg_response_hrs", 2.0),
        profile.get("cg_cancellation_rate", 0.05),
        profile.get("cg_background_clear", 1),
        profile.get("cg_hours_avail_wk", 15),
        profile.get("pt_age", 78),
        profile.get("pt_adl_score", 3),
        profile.get("pt_cognitive_score", 22),
        profile.get("pt_num_conditions", 3),
        profile.get("pt_prev_caregivers", 2),
        profile.get("pt_family_rating", 4.2),
        profile.get("pt_care_hrs_wk", 15),
        encode_loc(profile.get("pt_location_type", "urban")),
        encode_care(profile.get("care_type", "Companionship")),
        profile.get("specialty_match", 1),
        profile.get("distance_miles", 5.0),
        profile.get("schedule_overlap", 0.8),
        profile.get("trial_session_rating", 4.0),
    ]
    prob = xgb_a.predict_proba([row])[0][1]
    risk = "HIGH" if prob > 0.55 else ("MEDIUM" if prob > 0.35 else "LOW")
    return {"failure_probability": round(prob, 3), "match_risk_level": risk}

def predict_escalation(session: dict) -> dict:
    row = [
        session.get("pt_age", 78),
        session.get("pt_adl_score", 3),
        session.get("pt_cognitive_score", 22),
        session.get("pt_num_conditions", 3),
        session.get("pt_prev_caregivers", 2),
        session.get("pt_family_rating", 4.2),
        session.get("pt_care_hrs_wk", 15),
        encode_loc(session.get("pt_location_type", "urban")),
        session.get("session_frequency", 6),
        session.get("avg_session_duration", 3.0),
        session.get("session_cancel_count", 1),
        session.get("mood_score_trend", 0.1),
        session.get("mobility_change", 0.0),
        session.get("medication_adherence", 0.85),
    ]
    proba = xgb_b.predict_proba([row])[0]
    cls   = xgb_b.predict([row])[0]
    label = ["LOW", "MEDIUM", "HIGH"][cls]
    return {
        "escalation_risk": label,
        "prob_low":    round(proba[0], 3),
        "prob_medium": round(proba[1], 3),
        "prob_high":   round(proba[2], 3),
    }

# ── Demo Case 1: High-risk match ─────────────────────────────────────────────
case1 = {
    "cg_major": "Biology", "cg_year": 1, "cg_prior_matches": 0,
    "cg_avg_rating": 3.2,  "cg_response_hrs": 18.0, "cg_cancellation_rate": 0.28,
    "cg_background_clear": 1, "cg_hours_avail_wk": 5,
    "pt_age": 87, "pt_adl_score": 5, "pt_cognitive_score": 14,
    "pt_num_conditions": 5, "pt_prev_caregivers": 6,
    "pt_family_rating": 3.1, "pt_care_hrs_wk": 30,
    "pt_location_type": "rural", "care_type": "Memory Care",
    "specialty_match": 0, "distance_miles": 32, "schedule_overlap": 0.35,
    "trial_session_rating": 2.8,
}
result1 = predict_match(case1)
print(f"\n  Case 1 (Expected HIGH risk):")
print(f"    Failure Probability : {result1['failure_probability']}")
print(f"    Match Risk Level    : {result1['match_risk_level']}")

# ── Demo Case 2: Low-risk match ──────────────────────────────────────────────
case2 = {
    "cg_major": "Nursing", "cg_year": 4, "cg_prior_matches": 12,
    "cg_avg_rating": 4.8, "cg_response_hrs": 0.8, "cg_cancellation_rate": 0.02,
    "cg_background_clear": 1, "cg_hours_avail_wk": 20,
    "pt_age": 72, "pt_adl_score": 2, "pt_cognitive_score": 26,
    "pt_num_conditions": 2, "pt_prev_caregivers": 1,
    "pt_family_rating": 4.7, "pt_care_hrs_wk": 10,
    "pt_location_type": "suburban", "care_type": "Companionship",
    "specialty_match": 1, "distance_miles": 3.5, "schedule_overlap": 0.92,
    "trial_session_rating": 4.6,
}
result2 = predict_match(case2)
print(f"\n  Case 2 (Expected LOW risk):")
print(f"    Failure Probability : {result2['failure_probability']}")
print(f"    Match Risk Level    : {result2['match_risk_level']}")

# ── Demo Case 3: High escalation patient ─────────────────────────────────────
case3 = {
    "pt_age": 84, "pt_adl_score": 5, "pt_cognitive_score": 16,
    "pt_num_conditions": 5, "pt_prev_caregivers": 4,
    "pt_family_rating": 3.5, "pt_care_hrs_wk": 20,
    "pt_location_type": "rural", "session_frequency": 3,
    "avg_session_duration": 1.5, "session_cancel_count": 3,
    "mood_score_trend": -1.2, "mobility_change": -0.8,
    "medication_adherence": 0.45,
}
result3 = predict_escalation(case3)
print(f"\n  Case 3 — Escalation Risk (Expected HIGH):")
print(f"    Risk Level : {result3['escalation_risk']}")
print(f"    P(Low)     : {result3['prob_low']}")
print(f"    P(Medium)  : {result3['prob_medium']}")
print(f"    P(High)    : {result3['prob_high']}")

# ── Summary table ────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("  CareShift — Final Model Summary")
print("=" * 70)
print(f"""
  ┌─────────────────────────────────┬────────────┬───────────────┐
  │ Module                          │ AUC-ROC    │ Avg Precision │
  ├─────────────────────────────────┼────────────┼───────────────┤
  │ A — Match Failure Predictor     │  {auc_a:.4f}  │    {ap_a:.4f}    │
  │ B — Care Escalation Scorer      │  {auc_b:.4f}  │     N/A*      │
  └─────────────────────────────────┴────────────┴───────────────┘
  * Multi-class; AUC computed via macro OvR
""")
print("  Output figures saved to:", OUTPUT_DIR)
print("  ✓  CareShift pipeline complete.\n")
