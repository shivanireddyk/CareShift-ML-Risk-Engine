# CareShift — ML-Powered Caregiver Risk Intelligence Engine

CareShift is a machine learning healthcare analytics system designed to:
- predict caregiver-patient match failures
- identify patients at risk of care escalation

The project uses synthetic HIPAA-safe healthcare data and explainable AI techniques to simulate operational healthcare intelligence workflows.

---

# Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- SHAP
- Matplotlib
- Seaborn

---

# Features

## Module A — Match Failure Prediction
Predicts whether a caregiver-patient assignment is likely to fail within 30 days.

### Key Signals
- caregiver ratings
- cancellation history
- schedule overlap
- specialty match
- trial session feedback

---

## Module B — Care Escalation Risk Prediction
Predicts whether a patient is at LOW, MEDIUM, or HIGH risk of requiring escalated care.

### Key Signals
- ADL dependency
- cognitive score
- medication adherence
- mobility decline
- mood trends

---

# Exploratory Data Analysis

The project includes healthcare analytics visualizations such as:
- match failure analysis
- caregiver performance trends
- patient risk distributions
- correlation heatmaps

## EDA Dashboard

![EDA Dashboard](Outputs./fig1_eda.png)

---

# Model Performance

The ML pipeline evaluates:
- ROC Curves
- Precision-Recall Curves
- Confusion Matrices
- Feature Importance

## Model Performance Dashboard

![Performance Dashboard](Outputs./fig2_model_performance.png)

---

# Explainable AI (SHAP)

SHAP explainability was integrated to understand:
- why matches fail
- which patient features increase escalation risk
- feature importance across models

## SHAP Explainability

![SHAP Dashboard](Outputs./fig3_shap_explainability.png)

---

# Terminal Execution Output

The complete ML pipeline was successfully executed including:
- dataset generation
- model training
- evaluation
- SHAP explainability
- live inference simulation

![Terminal Output](output.png)

---

# Project Structure

```bash
CareShift-ML-Risk-Engine/
│
├── careshift_main.py
├── requirements.txt
├── output.png
├── Outputs./
│   ├── fig1_eda.png
│   ├── fig2_model_performance.png
│   └── fig3_shap_explainability.png
```

---

# Run Locally

```bash
git clone https://github.com/YOUR_USERNAME/CareShift-ML-Risk-Engine.git
cd CareShift-ML-Risk-Engine

python -m venv venv
source venv/bin/activate

pip install -r requirements.txt

python careshift_main.py
```

---

# Future Improvements

- FastAPI deployment
- cloud deployment
- real-time healthcare dashboards
- temporal patient monitoring
- LLM-generated patient summaries

---

# Author

Shivani Krishnama  
MS Computer Science — University of Central Florida
