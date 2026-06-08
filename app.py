import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import os
import sqlite3
try:
    import shap
except ImportError:
    shap = None
from typing import Tuple

from src.roi_engine import ROIEngine
from src.explainer import ModelExplainer
from src.data_pipeline import DataPipeline

# Config
st.set_page_config(page_title="Churn Intelligence Platform", page_icon="📊", layout="wide")

# Initialize Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_RAW = os.path.join(BASE_DIR, "data", "raw", "WA_Fn-UseC_-Telco-Customer-Churn.csv")
DATA_PROC_DIR = os.path.join(BASE_DIR, "data", "processed")
MODELS_DIR = os.path.join(BASE_DIR, "models")
DB_PATH = os.path.join(BASE_DIR, "predictions.db")

# Helper Functions
@st.cache_data
def load_raw_data() -> pd.DataFrame:
    try:
        return pd.read_csv(DATA_RAW)
    except Exception:
        return pd.DataFrame()

@st.cache_resource
def load_models_and_preprocessors() -> Tuple:
    try:
        model = joblib.load(os.path.join(MODELS_DIR, "best_model.joblib"))
        scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
        le_dict = joblib.load(os.path.join(MODELS_DIR, "label_encoders.pkl"))
        feature_names = joblib.load(os.path.join(MODELS_DIR, "feature_names.pkl"))
        return model, scaler, le_dict, feature_names
    except Exception as e:
        return None, None, None, None

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS batch_predictions
                 (id INTEGER PRIMARY KEY AUTOINCREMENT, 
                  customer_id TEXT, 
                  churn_probability REAL, 
                  risk_level TEXT,
                  timestamp DATETIME DEFAULT CURRENT_TIMESTAMP)''')
    conn.commit()
    conn.close()

# App layout and styling
st.title("Customer Churn Intelligence Platform")

st.markdown("""
<style>
    .metric-card {
        background-color: #1e1e1e;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #00E676;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
    }
    .metric-value { font-size: 2rem; font-weight: bold; color: white; }
    .metric-label { font-size: 1rem; color: #b0bec5; }
    .risk-high { color: #ff5252; font-weight: bold; }
    .risk-med { color: #ffa000; font-weight: bold; }
    .risk-low { color: #00e676; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

# Navigation
page = st.sidebar.radio("Navigation", [
    "Executive Summary", 
    "Model Performance", 
    "Individual Risk Analyzer", 
    "Business ROI Calculator", 
    "Batch Prediction"
])

raw_data = load_raw_data()
model, scaler, le_dict, feature_names = load_models_and_preprocessors()

# ----------------- PAGE 1: EXECUTIVE SUMMARY -----------------
if page == "Executive Summary":
    st.header("Executive Summary")
    
    if raw_data.empty:
        st.warning("Raw data not found. Please ensure the Kaggle dataset is in `data/raw/`.")
    else:
        # Calculate KPIs
        total_customers = len(raw_data)
        
        raw_data['TotalCharges'] = pd.to_numeric(raw_data['TotalCharges'].replace(" ", np.nan))
        raw_data['TotalCharges'] = raw_data['TotalCharges'].fillna(0)
        
        churn_rate = (raw_data['Churn'] == 'Yes').mean() * 100
        
        # Approximate revenue at risk (Monthly charges of churned customers * 12)
        churned_rev = raw_data[raw_data['Churn'] == 'Yes']['MonthlyCharges'].sum() * 12
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown(f'<div class="metric-card"><div class="metric-label">Total Customers</div><div class="metric-value">{total_customers:,}</div></div>', unsafe_allow_html=True)
        with col2:
            st.markdown(f'<div class="metric-card" style="border-left-color: #ff5252;"><div class="metric-label">Historic Churn Rate</div><div class="metric-value">{churn_rate:.1f}%</div></div>', unsafe_allow_html=True)
        with col3:
            st.markdown(f'<div class="metric-card" style="border-left-color: #ffa000;"><div class="metric-label">Annual Revenue at Risk</div><div class="metric-value">${churned_rev:,.0f}</div></div>', unsafe_allow_html=True)
            
        st.write("---")
        
        col_chart1, col_chart2 = st.columns(2)
        
        with col_chart1:
            # Donut chart
            fig1 = px.pie(raw_data, names='Churn', title="Churners vs Retained", hole=0.5, color='Churn', color_discrete_map={'Yes': '#ff5252', 'No': '#00e676'})
            st.plotly_chart(fig1, use_container_width=True)
            
        with col_chart2:
            # Churn by contract
            churn_contract = raw_data.groupby(['Contract', 'Churn']).size().reset_index(name='count')
            fig2 = px.bar(churn_contract, x='Contract', y='count', color='Churn', title="Churn by Contract Type", barmode='group', color_discrete_map={'Yes': '#ff5252', 'No': '#00e676'})
            st.plotly_chart(fig2, use_container_width=True)


# ----------------- PAGE 2: MODEL PERFORMANCE -----------------
elif page == "Model Performance":
    st.header("Model Performance")
    
    if model is None:
        st.warning("Model not trained yet. Run the training pipeline first.")
    else:
        st.success(f"Best Model Loaded: {type(model).__name__}")
        
        # We can simulate loading ROC curves here if we had saved predictions, 
        # but to keep it simple, we just show feature importance if it's tree-based
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            feat_imp_df = pd.DataFrame({
                'Feature': feature_names,
                'Importance': importances
            }).sort_values(by='Importance', ascending=True).tail(15)
            
            fig = px.bar(feat_imp_df, x='Importance', y='Feature', orientation='h', title="Top 15 Feature Importances (Global)")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Feature importance not directly available for this model type.")
            
        # Optional: Add static confusion matrix images here if saved during training

# ----------------- PAGE 3: INDIVIDUAL RISK ANALYZER -----------------
elif page == "Individual Risk Analyzer":
    st.header("Individual Customer Risk Analyzer")
    
    if model is None:
        st.warning("Model not trained yet. Run the training pipeline first.")
    else:
        # Create a form to input customer details
        with st.form("customer_input"):
            col1, col2, col3 = st.columns(3)
            
            with col1:
                tenure = st.number_input("Tenure (months)", min_value=0, max_value=100, value=12)
                monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=200.0, value=70.0)
                total_charges = st.number_input("Total Charges ($)", min_value=0.0, max_value=10000.0, value=840.0)
                contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
                
            with col2:
                internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
                tech_support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
                online_security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
                partner = st.selectbox("Partner", ["Yes", "No"])
                
            with col3:
                dependents = st.selectbox("Dependents", ["Yes", "No"])
                multiple_lines = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
                paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
                payment_method = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
                
            submit = st.form_submit_button("Analyze Risk")
            
        if submit:
            # We must process this single row exactly like the pipeline
            pipeline = DataPipeline(raw_data_path="", processed_data_dir="")
            pipeline.scaler = scaler
            pipeline.label_encoders = le_dict
            
            # Create dict matching raw columns
            input_dict = {
                'gender': 'Male', 'SeniorCitizen': 0, 'Partner': partner, 'Dependents': dependents,
                'tenure': tenure, 'PhoneService': 'Yes' if multiple_lines != 'No phone service' else 'No',
                'MultipleLines': multiple_lines, 'InternetService': internet_service,
                'OnlineSecurity': online_security, 'OnlineBackup': 'No',
                'DeviceProtection': 'No', 'TechSupport': tech_support,
                'StreamingTV': 'No', 'StreamingMovies': 'No', 'Contract': contract,
                'PaperlessBilling': paperless_billing, 'PaymentMethod': payment_method,
                'MonthlyCharges': monthly_charges, 'TotalCharges': str(total_charges),
                'Churn': 'No' # Dummy
            }
            
            df_input = pd.DataFrame([input_dict])
            df_clean = pipeline.clean_data(df_input)
            df_fe = pipeline.feature_engineering(df_clean)
            df_proc = pipeline.encode_and_scale(df_fe, is_training=False).drop(columns=['Churn'])
            
            # Reorder columns to match feature names
            df_proc = df_proc[feature_names]
            
            # Use explainer
            try:
                explainer = ModelExplainer(MODELS_DIR)
                local_exp = explainer.explain_local_instance(df_proc)
                prob = local_exp['churn_probability'] * 100
                
                # Gauge Chart
                fig = go.Figure(go.Indicator(
                    mode = "gauge+number",
                    value = prob,
                    title = {'text': "Churn Probability (%)"},
                    gauge = {
                        'axis': {'range': [None, 100]},
                        'bar': {'color': "darkgray"},
                        'steps': [
                            {'range': [0, 30], 'color': "#00e676"},
                            {'range': [30, 70], 'color': "#ffa000"},
                            {'range': [70, 100], 'color': "#ff5252"}
                        ],
                    }
                ))
                
                col_res1, col_res2 = st.columns([1, 1])
                with col_res1:
                    st.plotly_chart(fig)
                    
                with col_res2:
                    st.subheader("Risk Analysis")
                    if prob < 30:
                        st.markdown("<h3 class='risk-low'>LOW RISK</h3>", unsafe_allow_html=True)
                        st.write("Customer is likely to stay.")
                    elif prob < 70:
                        st.markdown("<h3 class='risk-med'>MEDIUM RISK</h3>", unsafe_allow_html=True)
                        st.write("Customer shows some signs of churn. Consider a check-in call.")
                    else:
                        st.markdown("<h3 class='risk-high'>HIGH RISK</h3>", unsafe_allow_html=True)
                        st.write("Immediate intervention required. Offer retention discount.")
                        
                    st.subheader("Top Risk Factors (SHAP)")
                    st.text(local_exp['explanation_text'])
                    
            except Exception as e:
                st.error(f"Error generating explanation: {e}")


# ----------------- PAGE 4: BUSINESS ROI CALCULATOR -----------------
elif page == "Business ROI Calculator":
    st.header("Business ROI Calculator")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("Campaign Parameters")
        avg_rev = st.slider("Avg Monthly Revenue ($)", 10, 200, 70)
        cost_per_cust = st.slider("Campaign Cost per Customer ($)", 5, 100, 20)
        conv_rate = st.slider("Expected Conversion Rate (%)", 1, 50, 15) / 100.0
        
    with col2:
        if model is not None:
            # Generate mock predictions based on test set or just random for demonstration if test not found
            test_path = os.path.join(DATA_PROC_DIR, "test.csv")
            if os.path.exists(test_path):
                test_df = pd.read_csv(test_path)
                X_test = test_df.drop(columns=['Churn'])
                probs = model.predict_proba(X_test[feature_names])[:, 1]
                
                eval_df = pd.DataFrame({
                    'Churn_Probability': probs,
                    'MonthlyCharges': [avg_rev] * len(probs) # Simplify for UI
                })
                
                engine = ROIEngine(avg_monthly_revenue=avg_rev, 
                                   retention_campaign_cost_per_customer=cost_per_cust, 
                                   conversion_rate=conv_rate)
                                   
                roi_res = engine.calculate_roi(eval_df)
                
                st.subheader("Projected ROI Outcomes")
                st.metric("Total Campaign Cost", f"${roi_res['campaign_cost']:,.0f}")
                st.metric("Expected Annual Revenue Saved", f"${roi_res['expected_annual_revenue_saved']:,.0f}", delta=f"${roi_res['expected_annual_revenue_saved']:,.0f}")
                st.metric("Net Profit", f"${roi_res['net_profit']:,.0f}", delta=f"{roi_res['roi_percentage']:.1f}% ROI")
                
                # Chart
                fig = go.Figure(data=[
                    go.Bar(name='Cost', x=['Campaign'], y=[roi_res['campaign_cost']], marker_color='#ff5252'),
                    go.Bar(name='Revenue Saved', x=['Campaign'], y=[roi_res['expected_annual_revenue_saved']], marker_color='#00e676')
                ])
                fig.update_layout(title="Cost vs Revenue Saved", barmode='group')
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Test data not found to run simulation.")
        else:
            st.warning("Model required to calculate ROI.")


# ----------------- PAGE 5: BATCH PREDICTION -----------------
elif page == "Batch Prediction":
    st.header("Batch Prediction")
    init_db()
    
    uploaded_file = st.file_uploader("Upload CSV file for Batch Prediction", type=['csv'])
    
    if uploaded_file is not None and model is not None:
        try:
            batch_df = pd.read_csv(uploaded_file)
            st.write(f"Loaded {len(batch_df)} rows.")
            
            if st.button("Run Predictions"):
                with st.spinner("Processing data and generating predictions..."):
                    pipeline = DataPipeline(raw_data_path="", processed_data_dir="")
                    pipeline.scaler = scaler
                    pipeline.label_encoders = le_dict
                    
                    df_clean = pipeline.clean_data(batch_df)
                    df_fe = pipeline.feature_engineering(df_clean)
                    df_proc = pipeline.encode_and_scale(df_fe, is_training=False)
                    
                    if 'Churn' in df_proc.columns:
                        df_proc = df_proc.drop(columns=['Churn'])
                        
                    df_proc = df_proc[feature_names]
                    
                    probs = model.predict_proba(df_proc)[:, 1]
                    
                    results_df = batch_df.copy()
                    results_df['Churn_Probability'] = probs
                    results_df['Risk_Level'] = pd.cut(probs, bins=[0, 0.3, 0.7, 1.0], labels=['Low', 'Medium', 'High'])
                    
                    # Store in DB
                    conn = sqlite3.connect(DB_PATH)
                    for idx, row in results_df.iterrows():
                        cust_id = row.get('customerID', f"UNKNOWN_{idx}")
                        conn.execute("INSERT INTO batch_predictions (customer_id, churn_probability, risk_level) VALUES (?, ?, ?)",
                                     (str(cust_id), float(row['Churn_Probability']), str(row['Risk_Level'])))
                    conn.commit()
                    conn.close()
                    
                    st.success("Predictions generated and stored in SQLite database successfully!")
                    
                    # Display top high risk
                    st.subheader("Top High-Risk Customers")
                    high_risk = results_df.sort_values(by='Churn_Probability', ascending=False).head(10)
                    st.dataframe(high_risk[['customerID', 'Churn_Probability', 'Risk_Level']])
                    
                    # Download link
                    csv = results_df.to_csv(index=False).encode('utf-8')
                    st.download_button("Download Predictions CSV", data=csv, file_name="predictions.csv", mime="text/csv")
                    
        except Exception as e:
            st.error(f"Error processing batch file: {e}")
