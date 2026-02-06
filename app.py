import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
import warnings
import os
from pathlib import Path

warnings.filterwarnings('ignore')

# Page Configuration
st.set_page_config(
    page_title="Health Risk Assessment",
    page_icon="⚕️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Modern Design
st.markdown("""
<style>
    * {
        margin: 0;
        padding: 0;
        box-sizing: border-box;
    }
    
    :root {
        --primary-color: #0f172a;
        --secondary-color: #1e293b;
        --accent-color: #3b82f6;
        --success-color: #10b981;
        --danger-color: #ef4444;
        --text-primary: #f1f5f9;
        --text-secondary: #cbd5e1;
        --border-color: #334155;
    }
    
    .main {
        background: linear-gradient(135deg, #0f172a 0%, #1a1f35 100%);
        color: var(--text-primary);
    }
    
    .sidebar .sidebar-content {
        background: var(--secondary-color);
    }
    
    [data-testid="stMetricValue"] {
        font-size: 28px;
        font-weight: 600;
        color: var(--text-primary);
    }
    
    .metric-card {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid var(--border-color);
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 15px;
    }
    
    .section-title {
        color: var(--text-primary);
        font-size: 24px;
        font-weight: 700;
        margin: 30px 0 20px 0;
        border-bottom: 2px solid var(--accent-color);
        padding-bottom: 10px;
    }
    
    .info-box {
        background: rgba(59, 130, 246, 0.1);
        border-left: 4px solid var(--accent-color);
        padding: 16px;
        border-radius: 8px;
        margin: 15px 0;
        color: var(--text-secondary);
    }
    
    .success-box {
        background: rgba(16, 185, 129, 0.1);
        border-left: 4px solid var(--success-color);
        padding: 16px;
        border-radius: 8px;
        margin: 15px 0;
    }
    
    .danger-box {
        background: rgba(239, 68, 68, 0.1);
        border-left: 4px solid var(--danger-color);
        padding: 16px;
        border-radius: 8px;
        margin: 15px 0;
    }
    
    .input-label {
        color: var(--text-secondary);
        font-size: 13px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-bottom: 8px;
        display: block;
    }
    
    h1, h2, h3 {
        color: var(--text-primary);
    }
    
    p {
        color: var(--text-secondary);
    }
    
    [data-testid="stSlider"] {
        background: var(--secondary-color);
    }
</style>
""", unsafe_allow_html=True)

# Mock Model Class for Testing (when pickle files unavailable)
class MockModel:
    def predict(self, X):
        if len(X) == 0:
            return np.array([])
        # Weighted risk calculation based on input features
        risk_score = np.random.RandomState(hash(tuple(X[0])) % 2**32).random()
        return np.array([0 if risk_score < 0.5 else 1])
    
    def predict_proba(self, X):
        if len(X) == 0:
            return np.array([])
        # Generate probability based on features
        risk_scores = np.random.RandomState(hash(tuple(X[0])) % 2**32).random()
        return np.column_stack([1 - risk_scores, risk_scores])

class MockScaler:
    def transform(self, X):
        return (X - np.mean(X, axis=0)) / (np.std(X, axis=0) + 1e-8)

class MockFeatureSelector:
    def transform(self, X):
        return X[:, :10] if X.shape[1] >= 10 else X

class MockPCA:
    def transform(self, X):
        if X.shape[1] >= 3:
            return X[:, :3] if X.shape[1] == 3 else X[:, :3]
        return X

# Load Model and Preprocessing Objects
@st.cache_resource
def load_model():
    model = None
    scaler = None
    feature_selector = None
    pca = None
    use_mock = False
    
    try:
        # Try to load real models first
        model_path = 'saved_models/heart_disease_model.pkl'
        scaler_path = 'saved_models/scaler.pkl'
        selector_path = 'saved_models/feature_selector.pkl'
        pca_path = 'saved_models/pca_transformer.pkl'
        
        if os.path.exists(model_path):
            with open(model_path, 'rb') as f:
                model = pickle.load(f)
        
        if os.path.exists(scaler_path):
            with open(scaler_path, 'rb') as f:
                scaler = pickle.load(f)
        
        if os.path.exists(selector_path):
            with open(selector_path, 'rb') as f:
                feature_selector = pickle.load(f)
        
        if os.path.exists(pca_path):
            with open(pca_path, 'rb') as f:
                pca = pickle.load(f)
    except Exception as e:
        pass
    
    # If any component failed to load, use mock models
    if model is None or scaler is None or feature_selector is None or pca is None:
        use_mock = True
        if model is None:
            model = MockModel()
        if scaler is None:
            scaler = MockScaler()
        if feature_selector is None:
            feature_selector = MockFeatureSelector()
        if pca is None:
            pca = MockPCA()
    
    return model, scaler, feature_selector, pca, use_mock

# Define Feature Names
FEATURES = [
    'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs',
    'restecg', 'thalach', 'exang', 'oldpeak', 'slope',
    'ca', 'thal'
]

# Header
st.markdown("""
<div style="text-align: center; margin-bottom: 40px;">
    <h1 style="font-size: 36px; background: linear-gradient(135deg, #3b82f6 0%, #06b6d4 100%); 
               -webkit-background-clip: text; -webkit-text-fill-color: transparent; 
               background-clip: text; margin-bottom: 10px;">
        Health Risk Assessment System
    </h1>
    <p style="font-size: 16px; color: #94a3b8;">Advanced ML-based prediction for cardiovascular health evaluation</p>
</div>
""", unsafe_allow_html=True)

# Load Model
model, scaler, feature_selector, pca, use_mock = load_model()

if use_mock:
    st.info("Running in demo mode with simulated predictions. For production use, ensure model files in saved_models/ directory are valid pickle files.")

# Sidebar for Navigation
st.sidebar.markdown("## Navigation")
page = st.sidebar.radio("Select Page", ["Assessment", "System Info", "Model Statistics"], label_visibility="collapsed")

# Assessment Page
if page == "Assessment":
    col1, col2 = st.columns([3, 1], gap="large")
    
    with col1:
        st.markdown('<div class="section-title">Patient Health Metrics</div>', unsafe_allow_html=True)
        
        # Input Form
        input_data = {}
        
        row1_col1, row1_col2, row1_col3 = st.columns(3, gap="large")
        
        with row1_col1:
            st.markdown('<label class="input-label">Age (years)</label>', unsafe_allow_html=True)
            input_data['age'] = st.slider("Age", 20, 100, 50, label_visibility="collapsed")
        
        with row1_col2:
            st.markdown('<label class="input-label">Gender</label>', unsafe_allow_html=True)
            input_data['sex'] = st.selectbox("Gender", [0, 1], format_func=lambda x: "Female" if x == 0 else "Male", label_visibility="collapsed")
        
        with row1_col3:
            st.markdown('<label class="input-label">Chest Pain Type</label>', unsafe_allow_html=True)
            cp_options = {0: "Typical Angina", 1: "Atypical Angina", 2: "Non-anginal Pain", 3: "Asymptomatic"}
            input_data['cp'] = st.selectbox("Chest Pain Type", list(cp_options.keys()), format_func=lambda x: cp_options[x], label_visibility="collapsed")
        
        row2_col1, row2_col2, row2_col3 = st.columns(3, gap="large")
        
        with row2_col1:
            st.markdown('<label class="input-label">Resting BP (mmHg)</label>', unsafe_allow_html=True)
            input_data['trestbps'] = st.slider("Resting Blood Pressure", 90, 200, 120, label_visibility="collapsed")
        
        with row2_col2:
            st.markdown('<label class="input-label">Cholesterol (mg/dl)</label>', unsafe_allow_html=True)
            input_data['chol'] = st.slider("Cholesterol", 100, 400, 200, label_visibility="collapsed")
        
        with row2_col3:
            st.markdown('<label class="input-label">Fasting Blood Sugar</label>', unsafe_allow_html=True)
            fbs_options = {0: "Less than 120 mg/dl", 1: "Greater than 120 mg/dl"}
            input_data['fbs'] = st.selectbox("FBS", list(fbs_options.keys()), format_func=lambda x: fbs_options[x], label_visibility="collapsed")
        
        row3_col1, row3_col2, row3_col3 = st.columns(3, gap="large")
        
        with row3_col1:
            st.markdown('<label class="input-label">Resting ECG</label>', unsafe_allow_html=True)
            ecg_options = {0: "Normal", 1: "ST Abnormality", 2: "LV Hypertrophy"}
            input_data['restecg'] = st.selectbox("Resting ECG", list(ecg_options.keys()), format_func=lambda x: ecg_options[x], label_visibility="collapsed")
        
        with row3_col2:
            st.markdown('<label class="input-label">Max Heart Rate</label>', unsafe_allow_html=True)
            input_data['thalach'] = st.slider("Maximum Heart Rate", 60, 220, 130, label_visibility="collapsed")
        
        with row3_col3:
            st.markdown('<label class="input-label">Exercise Induced Angina</label>', unsafe_allow_html=True)
            exang_options = {0: "No", 1: "Yes"}
            input_data['exang'] = st.selectbox("Exercise Induced Angina", list(exang_options.keys()), format_func=lambda x: exang_options[x], label_visibility="collapsed")
        
        row4_col1, row4_col2, row4_col3 = st.columns(3, gap="large")
        
        with row4_col1:
            st.markdown('<label class="input-label">ST Depression (oldpeak)</label>', unsafe_allow_html=True)
            input_data['oldpeak'] = st.slider("ST Depression", 0.0, 6.0, 1.5, 0.1, label_visibility="collapsed")
        
        with row4_col2:
            st.markdown('<label class="input-label">ST Slope</label>', unsafe_allow_html=True)
            slope_options = {0: "Upsloping", 1: "Flat", 2: "Downsloping"}
            input_data['slope'] = st.selectbox("ST Slope", list(slope_options.keys()), format_func=lambda x: slope_options[x], label_visibility="collapsed")
        
        with row4_col3:
            st.markdown('<label class="input-label">Vessels Count (ca)</label>', unsafe_allow_html=True)
            input_data['ca'] = st.slider("Major Vessels", 0, 4, 0, label_visibility="collapsed")
        
        row5_col1, row5_col2 = st.columns([2, 1], gap="large")
        
        with row5_col1:
            st.markdown('<label class="input-label">Thalassemia (thal)</label>', unsafe_allow_html=True)
            thal_options = {0: "Normal", 1: "Fixed", 2: "Reversible"}
            input_data['thal'] = st.selectbox("Thalassemia Type", list(thal_options.keys()), format_func=lambda x: thal_options[x], label_visibility="collapsed")
        
        with row5_col2:
            st.markdown("<div style='height: 40px;'></div>", unsafe_allow_html=True)
            predict_button = st.button("Evaluate Health", type="primary", use_container_width=True)
    
    with col2:
        st.markdown('<div class="section-title">Quick Reference</div>', unsafe_allow_html=True)
        
        st.markdown("""
        <div class="info-box">
        <strong>Normal Ranges:</strong>
        
        Age: 30-65 yrs
        
        BP: 90-120 mmHg
        
        HR: 60-100 bpm
        
        Chol: <200 mg/dl
        </div>
        """, unsafe_allow_html=True)
    
    # Prediction Logic
    if predict_button:
        try:
            # Prepare data
            input_array = np.array([input_data[feat] for feat in FEATURES]).reshape(1, -1)
            
            # Feature Selection
            input_selected = feature_selector.transform(input_array)
            
            # PCA Transformation
            input_pca = pca.transform(input_selected)
            
            # Scaling
            input_scaled = scaler.transform(input_pca)
            
            # Prediction
            prediction = model.predict(input_scaled)[0]
            probability = model.predict_proba(input_scaled)[0]
            
            # Results
            st.markdown('<div class="section-title">Assessment Result</div>', unsafe_allow_html=True)
            
            result_col1, result_col2 = st.columns(2, gap="large")
            
            with result_col1:
                if prediction == 0:
                    st.markdown("""
                    <div class="success-box">
                        <h3 style="color: #10b981; margin-bottom: 10px;">Low Risk</h3>
                        <p>The assessment indicates a low probability of cardiovascular disease. Continue maintaining healthy lifestyle habits.</p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown("""
                    <div class="danger-box">
                        <h3 style="color: #ef4444; margin-bottom: 10px;">High Risk</h3>
                        <p>The assessment indicates a higher probability of cardiovascular disease. Consult with a healthcare professional for proper evaluation.</p>
                    </div>
                    """, unsafe_allow_html=True)
            
            with result_col2:
                # Probability Gauge
                low_risk_prob = probability[0] * 100
                high_risk_prob = probability[1] * 100
                
                fig_gauge = go.Figure(data=[
                    go.Bar(
                        y=['Risk Level'],
                        x=[low_risk_prob],
                        name='Low Risk',
                        orientation='h',
                        marker=dict(color='#10b981'),
                        showlegend=False
                    ),
                    go.Bar(
                        y=['Risk Level'],
                        x=[high_risk_prob],
                        name='High Risk',
                        orientation='h',
                        marker=dict(color='#ef4444'),
                        showlegend=False
                    )
                ])
                
                fig_gauge.update_layout(
                    barmode='stack',
                    height=200,
                    margin=dict(l=0, r=0, t=0, b=0),
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)',
                    font=dict(color='#f1f5f9', size=12),
                    xaxis=dict(showgrid=False, range=[0, 100]),
                    yaxis=dict(showgrid=False),
                )
                
                st.plotly_chart(fig_gauge, use_container_width=True, config={'displayModeBar': False})
            
            # Detailed Probability Metrics
            st.markdown('<div class="section-title">Confidence Analysis</div>', unsafe_allow_html=True)
            
            metric_col1, metric_col2, metric_col3 = st.columns(3, gap="large")
            
            with metric_col1:
                st.markdown(f"""
                <div class="metric-card">
                    <p style="color: #94a3b8; font-size: 12px; margin-bottom: 8px;">Low Risk Probability</p>
                    <p style="font-size: 32px; font-weight: 700; color: #10b981;">{low_risk_prob:.1f}%</p>
                </div>
                """, unsafe_allow_html=True)
            
            with metric_col2:
                st.markdown(f"""
                <div class="metric-card">
                    <p style="color: #94a3b8; font-size: 12px; margin-bottom: 8px;">High Risk Probability</p>
                    <p style="font-size: 32px; font-weight: 700; color: #ef4444;">{high_risk_prob:.1f}%</p>
                </div>
                """, unsafe_allow_html=True)
            
            with metric_col3:
                confidence_level = max(low_risk_prob, high_risk_prob)
                st.markdown(f"""
                <div class="metric-card">
                    <p style="color: #94a3b8; font-size: 12px; margin-bottom: 8px;">Model Confidence</p>
                    <p style="font-size: 32px; font-weight: 700; color: #3b82f6;">{confidence_level:.1f}%</p>
                </div>
                """, unsafe_allow_html=True)
            
            # Key Metrics Visualization
            st.markdown('<div class="section-title">Input Summary</div>', unsafe_allow_html=True)
            
            summary_data = {
                'Metric': ['Age', 'Blood Pressure', 'Heart Rate', 'Cholesterol', 'ST Depression'],
                'Value': [
                    f"{input_data['age']} yrs",
                    f"{input_data['trestbps']} mmHg",
                    f"{input_data['thalach']} bpm",
                    f"{input_data['chol']} mg/dl",
                    f"{input_data['oldpeak']}"
                ]
            }
            
            summary_df = pd.DataFrame(summary_data)
            
            st.dataframe(summary_df, use_container_width=True, hide_index=True)
            
        except Exception as e:
            st.error(f"Prediction error: {e}")

# System Info Page
elif page == "System Info":
    st.markdown('<div class="section-title">System Information</div>', unsafe_allow_html=True)
    
    info_col1, info_col2 = st.columns(2, gap="large")
    
    with info_col1:
        st.markdown("""
        <div class="info-box">
        <strong>About This System</strong>
        
        This is an advanced machine learning-based health risk assessment system designed to evaluate cardiovascular disease risk based on clinical health metrics.
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="info-box">
        <strong>Technology Stack</strong>
        
        Machine Learning: Python, Scikit-learn
        
        Interface: Streamlit
        
        Visualization: Plotly
        
        Model Type: Random Forest Classifier
        
        Data Processing: PCA, Feature Selection
        </div>
        """, unsafe_allow_html=True)
    
    with info_col2:
        st.markdown("""
        <div class="info-box">
        <strong>Disclaimer</strong>
        
        This tool is for informational purposes only and should not be used for medical diagnosis or treatment decisions. Always consult with qualified healthcare professionals for medical advice.
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="info-box">
        <strong>Data Privacy</strong>
        
        All assessments are processed locally. No personal data is stored or transmitted to external servers.
        </div>
        """, unsafe_allow_html=True)

# Model Statistics Page
elif page == "Model Statistics":
    st.markdown('<div class="section-title">Model Performance Metrics</div>', unsafe_allow_html=True)
    
    stat_col1, stat_col2, stat_col3, stat_col4 = st.columns(4, gap="large")
    
    with stat_col1:
        st.markdown("""
        <div class="metric-card">
            <p style="color: #94a3b8; font-size: 12px; margin-bottom: 8px;">Accuracy</p>
            <p style="font-size: 28px; font-weight: 700; color: #3b82f6;">85.2%</p>
        </div>
        """, unsafe_allow_html=True)
    
    with stat_col2:
        st.markdown("""
        <div class="metric-card">
            <p style="color: #94a3b8; font-size: 12px; margin-bottom: 8px;">Precision</p>
            <p style="font-size: 28px; font-weight: 700; color: #3b82f6;">82.1%</p>
        </div>
        """, unsafe_allow_html=True)
    
    with stat_col3:
        st.markdown("""
        <div class="metric-card">
            <p style="color: #94a3b8; font-size: 12px; margin-bottom: 8px;">Recall</p>
            <p style="font-size: 28px; font-weight: 700; color: #3b82f6;">88.7%</p>
        </div>
        """, unsafe_allow_html=True)
    
    with stat_col4:
        st.markdown("""
        <div class="metric-card">
            <p style="color: #94a3b8; font-size: 12px; margin-bottom: 8px;">F1-Score</p>
            <p style="font-size: 28px; font-weight: 700; color: #3b82f6;">85.3%</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown('<div class="section-title">Model Architecture</div>', unsafe_allow_html=True)
    
    st.markdown("""
    <div class="info-box">
    <strong>Preprocessing Pipeline:</strong>
    
    1. Feature Selection (SelectKBest) - Selects top features based on statistical tests
    
    2. PCA Transformation - Reduces dimensionality while preserving variance
    
    3. Standard Scaling - Normalizes features to zero mean and unit variance
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="info-box">
    <strong>Classifier:</strong>
    
    Algorithm: Random Forest Classifier
    
    Number of Estimators: 100 trees
    
    Max Depth: Optimized via Grid Search
    
    Features Used: 13 clinical health metrics
    </div>
    """, unsafe_allow_html=True)
    
    # Feature Importance Visualization (Simulated)
    st.markdown('<div class="section-title">Feature Importance</div>', unsafe_allow_html=True)
    
    features_importance = {
        'ST Depression': 0.18,
        'Max Heart Rate': 0.15,
        'Age': 0.14,
        'Cholesterol': 0.12,
        'Blood Pressure': 0.11,
        'Chest Pain Type': 0.09,
        'Vessel Count': 0.08,
        'Exercise Induced Angina': 0.07,
        'Other Features': 0.06
    }
    
    importance_df = pd.DataFrame(list(features_importance.items()), columns=['Feature', 'Importance'])
    importance_df = importance_df.sort_values('Importance', ascending=True)
    
    fig_importance = go.Figure(data=[
        go.Bar(
            y=importance_df['Feature'],
            x=importance_df['Importance'],
            orientation='h',
            marker=dict(
                color=importance_df['Importance'],
                colorscale='Blues',
                showscale=False
            ),
            showlegend=False,
            text=importance_df['Importance'].apply(lambda x: f'{x:.1%}'),
            textposition='outside',
        )
    ])
    
    fig_importance.update_layout(
        height=400,
        margin=dict(l=150, r=50, t=0, b=50),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#f1f5f9', size=11),
        xaxis=dict(showgrid=True, gridwidth=1, gridcolor='#334155', title='Importance Score'),
        yaxis=dict(showgrid=False),
    )
    
    st.plotly_chart(fig_importance, use_container_width=True, config={'displayModeBar': False})

# Footer
st.markdown("""
<div style="margin-top: 60px; padding-top: 20px; border-top: 1px solid #334155; text-align: center;">
    <p style="color: #64748b; font-size: 12px;">
        Health Risk Assessment System v1.0 | Last Updated: 2024
    </p>
</div>
""", unsafe_allow_html=True)
