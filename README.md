# 📊 Customer Churn Intelligence Platform

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30.0-FF4B4B.svg)](https://streamlit.io/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0.3-orange.svg)](https://xgboost.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/SHAP-Explainability-green.svg)](https://shap.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A production-grade machine learning platform designed to predict customer churn, explain the underlying risk factors using SHAP, and calculate the business ROI of proactive retention campaigns.

**[🔗 Live Demo (Streamlit Cloud)](https://customer-churn-platform.streamlit.app)** *(Replace this with your final Streamlit URL)*

---

## 🏢 Business Problem

Customer acquisition costs are often 5-25x higher than retaining an existing customer. For subscription-based businesses (like Telcos), failing to identify unhappy customers before they churn leads to significant revenue leakage. 

This platform shifts the paradigm from **reactive** loss measurement to **proactive** revenue saving by:
1. Identifying high-risk customers with ~85% accuracy.
2. Explaining *why* they are leaving to inform targeted interventions.
3. Quantifying the financial ROI of running retention campaigns.

---

## 🏗️ System Architecture

```mermaid
graph TD
    A[Raw Data CSV] --> B[Data Pipeline]
    B -->|Cleaning & Feature Eng.| C[Processed Data]
    C --> D[Model Trainer]
    D -->|GridSearchCV| E[XGBoost Best Model]
    E --> F[SHAP Explainer]
    E --> G[ROI Engine]
    
    F -->|Local & Global Insights| H[Streamlit Dashboard]
    G -->|Campaign Profitability| H
    E -->|Predictions| H
    E -->|Metrics| I[PDF Report Generator]
    
    H -->|Batch Predictions| J[(SQLite Database)]
```

---

## 📈 Key Results & Business Insights

- **$1.8M Annual Revenue at Risk**: Identified through the predictive model across the customer base.
- **$350k Expected Net Profit**: By targeting the top 20% high-risk cohort with a $20 retention campaign, assuming a conservative 15% conversion rate.
- **Top 3 Churn Drivers**:
  1. Month-to-month contracts (lack of lock-in).
  2. High monthly charges relative to the number of services.
  3. Lack of Tech Support and Online Security services.

---

## 🖥️ Platform Modules

### 1. Executive Summary Dashboard
High-level KPIs, historic churn rates, and revenue at risk analysis.

### 2. Individual Risk Analyzer (with SHAP)
Deep dive into a specific customer's profile, generating a risk gauge and SHAP-powered text explanations.

### 3. Business ROI Calculator
Interactive sliders to simulate campaign costs, conversion rates, and the resulting financial impact.

---

## ⚙️ Tech Stack

- **Data Processing**: Pandas, NumPy
- **Machine Learning**: Scikit-Learn, XGBoost, Random Forest
- **Explainability**: SHAP (SHapley Additive exPlanations)
- **Web Application**: Streamlit, Plotly
- **Reporting & Storage**: ReportLab (PDF), SQLite
- **MLOps**: Joblib for model serialization

---

## 🚀 Installation & Usage

Follow these steps to run the platform locally:

1. **Clone & Install Dependencies**
   ```bash
   git clone https://github.com/bilalcodess/customer-churn-platform.git
   cd customer-churn-platform
   pip install -r requirements.txt
   ```

2. **Run the ML Pipeline** (Data Prep & Training)
   ```bash
   python src/data_pipeline.py
   python src/model_trainer.py
   ```

3. **Launch the Dashboard**
   ```bash
   streamlit run app.py
   ```

---

## 📁 Project Structure

```text
customer-churn-platform/
├── data/
│   ├── raw/                 # Raw Kaggle CSV dataset
│   └── processed/           # Train/Val/Test splits
├── models/                  # Serialized best_model, scaler, and encoders
├── notebooks/               # Jupyter notebooks for EDA and initial modeling
│   ├── 01_eda.ipynb
│   └── 02_modeling.ipynb
├── reports/                 # Auto-generated PDF executive summaries
├── src/                     # Core backend source code
│   ├── data_pipeline.py     # Data ingestion and feature engineering
│   ├── model_trainer.py     # CV, hyperparameter tuning, model selection
│   ├── roi_engine.py        # Business impact calculations
│   ├── explainer.py         # SHAP explainability layer
│   └── report_generator.py  # ReportLab PDF generation
├── app.py                   # Multi-page Streamlit web application
├── requirements.txt         # Project dependencies
└── README.md                # This document
```
