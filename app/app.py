import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import sys
from pathlib import Path

# Add src to path for imports
src_path = Path(__file__).parent.parent / 'src'
sys.path.insert(0, str(src_path))

from data_preprocessing import load_data, clean_data

# Configure page with professional settings
st.set_page_config(page_title="Telecom Churn Predictor", layout="wide", initial_sidebar_state="expanded")

# Professional grey-based CSS styling  
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700;800&display=swap');
    
    * {
        font-family: 'Poppins', sans-serif;
    }
    
    html, body, [data-testid="stAppViewContainer"] {
        background: #f8f9fa;
    }
    
    .main {
        background: linear-gradient(180deg, #f8f9fa 0%, #eef2f5 100%);
    }
    
    h1, h2, h3, h4, h5, h6 {
        color: #1a202c;
        font-weight: 700;
        letter-spacing: -0.5px;
    }
    
    h1 {
        font-size: 2.75rem;
        color: #1a202c;
        margin: 0;
        font-weight: 800;
        text-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    
    h2 {
        font-size: 1.95rem;
        color: #2d3748;
        margin-top: 2rem;
        margin-bottom: 1.2rem;
        font-weight: 700;
        border-bottom: 2px solid #cbd5e0;
        padding-bottom: 0.75rem;
    }
    
    h3 {
        font-size: 1.5rem;
        color: #2d3748;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
        font-weight: 700;
    }
    
    p {
        color: #4a5568;
        line-height: 1.6;
        font-weight: 400;
    }
    
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #fafbfc 0%, #f0f4f8 100%);
        border-right: 2px solid #e2e8f0;
    }
    
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2 {
        color: #2d3748;
    }
    
    [data-testid="metric-container"] {
        background: linear-gradient(135deg, #ffffff 0%, #f7fafc 100%);
        border: 1.5px solid #e2e8f0;
        border-radius: 14px;
        padding: 1.5rem;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.06);
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        backdrop-filter: blur(10px);
    }
    
    [data-testid="metric-container"]:hover {
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.12);
        border-color: #cbd5e0;
        transform: translateY(-2px);
    }
    
    .churn-alert {
        background: linear-gradient(135deg, #fc8181 0%, #f56565 100%);
        color: white;
        padding: 1.75rem;
        border-radius: 14px;
        margin: 2rem 0;
        box-shadow: 0 4px 20px rgba(245, 101, 101, 0.25);
        border-left: 5px solid rgba(255, 255, 255, 0.6);
        font-weight: 500;
        backdrop-filter: blur(10px);
    }
    
    .no-churn {
        background: linear-gradient(135deg, #6ee7b7 0%, #10b981 100%);
        color: white;
        padding: 1.75rem;
        border-radius: 14px;
        margin: 2rem 0;
        box-shadow: 0 4px 20px rgba(16, 185, 129, 0.25);
        border-left: 5px solid rgba(255, 255, 255, 0.6);
        font-weight: 500;
        backdrop-filter: blur(10px);
    }
    
    hr {
        border: none;
        height: 2px;
        background: linear-gradient(to right, transparent, #cbd5e0, transparent);
        margin: 2.5rem 0;
    }
    
    [data-testid="dataframe"] {
        border-radius: 14px;
        overflow: hidden;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.06);
    }
    
    button {
        background: linear-gradient(135deg, #4a5568 0%, #2d3748 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 0.85rem 1.75rem !important;
        font-weight: 700 !important;
        font-size: 0.95rem !important;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
        box-shadow: 0 4px 12px rgba(45, 55, 72, 0.2) !important;
        letter-spacing: 0.3px !important;
    }
    
    button span {
        color: white !important;
        font-weight: 700 !important;
    }
    
    button:hover {
        box-shadow: 0 8px 24px rgba(45, 55, 72, 0.3) !important;
        transform: translateY(-3px) !important;
        background: linear-gradient(135deg, #2d3748 0%, #1a202c 100%) !important;
    }
    
    button:hover span {
        color: white !important;
    }
    
    button:active {
        transform: translateY(-1px) !important;
    }
    
    /* Streamlit specific button styling */
    [data-testid="stBaseButton-primary"] {
        background: linear-gradient(135deg, #4a5568 0%, #2d3748 100%) !important;
        color: white !important;
    }
    
    [data-testid="stBaseButton-primary"] p {
        color: white !important;
        font-weight: 700 !important;
    }
    
    [data-testid="stBaseButton-primary"]:hover {
        background: linear-gradient(135deg, #2d3748 0%, #1a202c 100%) !important;
    }
    
    .stButton > button {
        background: linear-gradient(135deg, #4a5568 0%, #2d3748 100%) !important;
        color: white !important;
        font-weight: 700 !important;
    }
    
    .stButton > button:hover {
        background: linear-gradient(135deg, #2d3748 0%, #1a202c 100%) !important;
    }
    
    .stButton > button p {
        color: white !important;
        font-weight: 700 !important;
    }
    
    .stInfo {
        background: linear-gradient(135deg, #e6f3ff 0%, #f0f7ff 100%) !important;
        border: 1px solid #bee3f8 !important;
        border-radius: 12px !important;
        padding: 1.25rem !important;
        color: #2c5282 !important;
    }
    
    .stWarning {
        background: linear-gradient(135deg, #fef3c7 0%, #fef9e7 100%) !important;
        border: 1px solid #fcd34d !important;
        border-radius: 12px !important;
        padding: 1.25rem !important;
        color: #78350f !important;
    }
    
    .stError {
        background: linear-gradient(135deg, #fee2e2 0%, #fef2f2 100%) !important;
        border: 1px solid #fca5a5 !important;
        border-radius: 12px !important;
        padding: 1.25rem !important;
        color: #7f1d1d !important;
    }
    
    .stSuccess {
        background: linear-gradient(135deg, #d1fae5 0%, #ecfdf5 100%) !important;
        border: 1px solid #6ee7b7 !important;
        border-radius: 12px !important;
        padding: 1.25rem !important;
        color: #065f46 !important;
    }
    
    .streamlit-expanderHeader {
        background: linear-gradient(135deg, #f7fafc 0%, #edf2f7 100%) !important;
        border: 1px solid #cbd5e0 !important;
        border-radius: 10px !important;
        padding: 1rem !important;
        font-weight: 600 !important;
        color: #2d3748 !important;
    }
    
    .streamlit-expanderHeader:hover {
        background: linear-gradient(135deg, #edf2f7 0%, #e2e8f0 100%) !important;
        border-color: #a0aec0 !important;
    }
    
    [data-testid="fileUploadDropzone"] {
        border: 2px dashed #cbd5e0 !important;
        border-radius: 12px !important;
        background: linear-gradient(135deg, rgba(247, 250, 252, 0.6) 0%, rgba(237, 242, 247, 0.6) 100%) !important;
    }
    
    [data-testid="fileUploadDropzone"]:hover {
        border-color: #a0aec0 !important;
        background: linear-gradient(135deg, rgba(237, 242, 247, 0.6) 0%, rgba(226, 232, 240, 0.6) 100%) !important;
    }
    
    /* File upload button text styling - LIGHT BACKGROUND */
    [data-testid="fileUploadDropzone"] button {
        background: linear-gradient(135deg, #667eea 0%, #5568d3 100%) !important;
        color: #ffffff !important;
        font-weight: 900 !important;
        border-radius: 8px !important;
        padding: 0.75rem 1.5rem !important;
        border: none !important;
    }
    
    [data-testid="fileUploadDropzone"] button:hover {
        background: linear-gradient(135deg, #5568d3 0%, #4557b8 100%) !important;
    }
    
    /* All text inside upload button */
    [data-testid="fileUploadDropzone"] button p {
        color: #ffffff !important;
        font-weight: 900 !important;
        font-size: 0.95rem !important;
    }
    
    [data-testid="fileUploadDropzone"] button span {
        color: #ffffff !important;
        font-weight: 900 !important;
    }
    
    [data-testid="fileUploadDropzone"] button div {
        color: #ffffff !important;
    }
    
    [data-testid="fileUploadDropzone"] button * {
        color: #ffffff !important;
    }
    
    /* SVG icon color */
    [data-testid="fileUploadDropzone"] button svg {
        stroke: #ffffff !important;
        fill: #ffffff !important;
    }
    
    /* Streamlit upload button specific */
    .stFileUploader {
        color: #2d3748 !important;
    }
    
    .stFileUploader label {
        color: #2d3748 !important;
        font-weight: 600 !important;
    }
    
    .stFileUploader p {
        color: #4a5568 !important;
    }
    
    /* Upload button label */
    [data-testid="fileUploadDropzone"] small {
        color: #4a5568 !important;
    }
    
    input, textarea, select {
        background-color: #ffffff !important;
        border: 1px solid #cbd5e0 !important;
        color: #2d3748 !important;
        border-radius: 8px !important;
    }
    
    input:focus, textarea:focus, select:focus {
        border-color: #4a5568 !important;
        box-shadow: 0 0 0 3px rgba(74, 85, 104, 0.1) !important;
    }
    
    ::-webkit-scrollbar {
        width: 10px;
        height: 10px;
    }
    
    ::-webkit-scrollbar-track {
        background: #f1f5f9;
    }
    
    ::-webkit-scrollbar-thumb {
        background: #cbd5e0;
        border-radius: 5px;
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: #a0aec0;
    }
    </style>
    """, unsafe_allow_html=True)

# Load model and scaler
@st.cache_resource
def load_model():
    """Load trained model and preprocessing artifacts"""
    model_path = Path(__file__).parent.parent / 'models' / 'model.pkl'
    scaler_path = Path(__file__).parent.parent / 'models' / 'scaler.pkl'
    features_path = Path(__file__).parent.parent / 'models' / 'feature_columns.pkl'
    
    if not model_path.exists():
        return None, None, None, "Models not found. Please train the model first."
    
    try:
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        features = joblib.load(features_path)
        return model, scaler, features, None
    except Exception as e:
        return None, None, None, str(e)

# Load data for reference
@st.cache_data
def load_reference_data():
    """Load reference data for visualizations"""
    data_path = Path(__file__).parent.parent / 'data' / 'raw' / 'telco_churn.csv'
    if data_path.exists():
        return pd.read_csv(data_path)
    return None

# Main UI
st.markdown("""
<div style='text-align: center; padding: 3rem 2rem; background: linear-gradient(135deg, #2d3748 0%, #1a202c 100%); 
border-radius: 16px; margin-bottom: 2rem; box-shadow: 0 8px 32px rgba(0, 0, 0, 0.15);'>
    <h1 style='color: white; margin: 0; font-size: 2.75rem; font-weight: 800; text-shadow: 0 2px 4px rgba(0,0,0,0.2);'>
        📞 Telecom Customer Churn Predictor
    </h1>
    <p style='color: rgba(255,255,255,0.9); margin-top: 0.75rem; font-size: 1.15rem; font-weight: 400; letter-spacing: 0.3px;'>
        Identify at-risk customers and drive retention campaigns with AI-powered predictions
    </p>
</div>
""", unsafe_allow_html=True)

# Load model
model, scaler, features, error = load_model()

if error:
    st.error(f"❌ Error: {error}")
    st.info("Please run the training pipeline first using `python src/train_model.py`")
    st.stop()

# Sidebar for navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio("Select a page:", ["Predict", "Data Overview", "Model Performance", "Batch Prediction"])

if page == "Predict":
    st.header("Single Customer Prediction")
    st.markdown("Enter customer details to predict churn probability")
    
    col1, col2 = st.columns(2)
    
    with col1:
        tenure = st.number_input("Tenure (months)", min_value=0, max_value=72, value=12, step=1)
        monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=200.0, value=50.0, step=1.0)
        total_charges = st.number_input("Total Charges ($)", min_value=0.0, max_value=10000.0, value=600.0, step=10.0)
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        internet_service = st.selectbox("Internet Service Type", ["DSL", "Fiber optic", "No"])
        
    with col2:
        phone_service = st.selectbox("Phone Service", ["Yes", "No"])
        online_security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
        tech_support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
        paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment_method = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
    
    # Create prediction button
    if st.button("🔮 Predict Churn", key="predict_button"):
        try:
            # Create input dataframe with all expected features
            input_data = pd.DataFrame({
                'tenure': [tenure],
                'MonthlyCharges': [monthly_charges],
                'TotalCharges': [total_charges],
                'PhoneService_Yes': [1 if phone_service == 'Yes' else 0],
                'OnlineSecurity_Yes': [1 if online_security == 'Yes' else 0],
                'OnlineSecurity_No internet service': [1 if online_security == 'No internet service' else 0],
                'TechSupport_Yes': [1 if tech_support == 'Yes' else 0],
                'TechSupport_No internet service': [1 if tech_support == 'No internet service' else 0],
                'PaperlessBilling_Yes': [1 if paperless_billing == 'Yes' else 0],
                'Contract_One year': [1 if contract == 'One year' else 0],
                'Contract_Two year': [1 if contract == 'Two year' else 0],
                'InternetService_Fiber optic': [1 if internet_service == 'Fiber optic' else 0],
                'InternetService_No': [1 if internet_service == 'No' else 0],
                'PaymentMethod_Credit card (automatic)': [1 if 'Credit card' in payment_method else 0],
                'PaymentMethod_Electronic check': [1 if 'Electronic check' in payment_method else 0],
                'PaymentMethod_Mailed check': [1 if 'Mailed check' in payment_method else 0],
            })
            
            # Fill missing columns with 0
            for col in features:
                if col not in input_data.columns:
                    input_data[col] = 0
            
            # Ensure columns have the right order
            input_data = input_data[features]
            
            # Scale input
            input_scaled = scaler.transform(input_data)
            
            # Predict
            prediction = model.predict(input_scaled)[0]
            probability = model.predict_proba(input_scaled)[0]
            
            # Display results
            st.markdown("---")
            st.subheader("Prediction Results")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Churn Probability", f"{probability[1]*100:.2f}%")
            
            with col2:
                st.metric("No-Churn Probability", f"{probability[0]*100:.2f}%")
            
            with col3:
                risk_level = "🔴 HIGH" if probability[1] > 0.6 else "🟡 MEDIUM" if probability[1] > 0.3 else "🟢 LOW"
                st.metric("Risk Level", risk_level)
            
            st.markdown("---")
            
            # Display prediction with styling
            if prediction == 1:
                st.markdown("""
                <div class="churn-alert">
                    <h3>⚠️ HIGH CHURN RISK</h3>
                    <p>This customer is predicted to have a high likelihood of churning. Consider retention strategies.</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="no-churn">
                    <h3>✅ LOW CHURN RISK</h3>
                    <p>This customer is predicted to have a low likelihood of churning.</p>
                </div>
                """, unsafe_allow_html=True)
            
            # Insights based on input
            st.subheader("📊 Customer Insights")
            insights_col1, insights_col2 = st.columns(2)
            
            with insights_col1:
                st.write(f"**Contract Duration:** {contract}")
                st.write(f"**Monthly Charges:** ${monthly_charges:.2f}")
                st.write(f"**Tenure:** {tenure} months")
            
            with insights_col2:
                st.write(f"**Internet Service:** {internet_service}")
                st.write(f"**Protection Services:** {online_security}, {tech_support}")
                st.write(f"**Total Charges:** ${total_charges:.2f}")
            
        except Exception as e:
            st.error(f"Error making prediction: {str(e)}")
            st.info("Make sure the model has been trained with all required features.")

elif page == "Data Overview":
    st.header("📈 Data Overview")
    
    ref_data = load_reference_data()
    
    if ref_data is not None:
        st.subheader("Dataset Statistics")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Customers", len(ref_data))
        
        with col2:
            churn_count = (ref_data['Churn'] == 'Yes').sum()
            st.metric("Churned Customers", churn_count)
        
        with col3:
            churn_rate = (churn_count / len(ref_data)) * 100
            st.metric("Churn Rate", f"{churn_rate:.2f}%")
        
        with col4:
            st.metric("Retention Rate", f"{100-churn_rate:.2f}%")
        
        st.markdown("---")
        
        # Data preview
        st.subheader("First 10 Records")
        st.dataframe(ref_data.head(10), use_container_width=True)
        
        # Column info
        st.subheader("Column Information")
        st.write(f"**Total Columns:** {len(ref_data.columns)}")
        st.write(f"**Data Shape:** {ref_data.shape}")
        
        with st.expander("View All Columns"):
            st.write(ref_data.columns.tolist())
    else:
        st.warning("Data not found")

elif page == "Model Performance":
    st.header("🎯 Model Performance Metrics")
    
    # Check if evaluation files exist
    visualizations_path = Path(__file__).parent.parent / 'visualizations'
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Model Information")
        st.info("""
        **Model Type:** Logistic Regression
        
        **Features:** All processed customer attributes
        
        **Data Split:** 80% train, 20% test
        
        **Preprocessing:** StandardScaler normalization
        """)
    
    with col2:
        st.subheader("About Predictions")
        st.info("""
        This model predicts the probability of customer churn based on:
        - Customer demographics
        - Service usage patterns
        - Contract details
        - Billing information
        
        **Use:** Identify at-risk customers for retention efforts
        """)
    
    # Load and display visualizations if they exist
    st.markdown("---")
    st.subheader("Evaluation Visualizations")
    
    if visualizations_path.exists():
        col1, col2 = st.columns(2)
        
        with col1:
            conf_matrix_path = visualizations_path / 'confusion_matrix.png'
            if conf_matrix_path.exists():
                st.image(str(conf_matrix_path), caption="Confusion Matrix", use_column_width=True)
        
        with col2:
            roc_curve_path = visualizations_path / 'roc_curve.png'
            if roc_curve_path.exists():
                st.image(str(roc_curve_path), caption="ROC Curve", use_column_width=True)
    else:
        st.info("Run `python src/evaluate_model.py` to generate performance visualizations")

elif page == "Batch Prediction":
    st.header("📋 Batch Prediction")
    st.markdown("Upload a CSV file with customer data to make predictions for multiple customers")
    
    # Create sample template
    with st.expander("📝 Download Sample Template"):
        st.markdown("**Required columns in your CSV:**")
        st.markdown("""
        - `tenure` (months as customer, 0-72)
        - `MonthlyCharges` (monthly bill, 0-200)
        - `TotalCharges` (cumulative total, 0-10000)
        - `PhoneService_Yes` (0 or 1)
        - `OnlineSecurity_Yes` (0 or 1)
        - `TechSupport_Yes` (0 or 1)
        - `PaperlessBilling_Yes` (0 or 1)
        - `Contract_One year` (0 or 1)
        - `Contract_Two year` (0 or 1)
        - `InternetService_Fiber optic` (0 or 1)
        - `PaymentMethod_Credit card (automatic)` (0 or 1)
        - `PaymentMethod_Electronic check` (0 or 1)
        - `PaymentMethod_Mailed check` (0 or 1)
        """)
        
        sample_data = pd.DataFrame({
            'tenure': [12, 24, 6],
            'MonthlyCharges': [50.0, 75.5, 30.0],
            'TotalCharges': [600.0, 1810.0, 180.0],
            'PhoneService_Yes': [1, 1, 0],
            'OnlineSecurity_Yes': [0, 1, 1],
            'OnlineSecurity_No internet service': [0, 0, 0],
            'TechSupport_Yes': [0, 1, 0],
            'TechSupport_No internet service': [0, 0, 0],
            'PaperlessBilling_Yes': [1, 0, 1],
            'Contract_One year': [0, 1, 0],
            'Contract_Two year': [0, 0, 1],
            'InternetService_Fiber optic': [0, 1, 0],
            'InternetService_No': [0, 0, 0],
            'PaymentMethod_Credit card (automatic)': [0, 0, 1],
            'PaymentMethod_Electronic check': [1, 0, 0],
            'PaymentMethod_Mailed check': [0, 1, 0],
        })
        
        csv_sample = sample_data.to_csv(index=False)
        st.download_button(
            label="⬇️ Download Sample CSV",
            data=csv_sample,
            file_name="sample_predictions.csv",
            mime="text/csv"
        )
        st.dataframe(sample_data, use_container_width=True)
    
    uploaded_file = st.file_uploader("Choose a CSV file with customer data", type="csv")
    
    if uploaded_file is not None:
        try:
            batch_data = pd.read_csv(uploaded_file)
            st.subheader(f"✅ Loaded {len(batch_data)} customers")
            st.dataframe(batch_data.head(10), use_container_width=True)
            
            if st.button("🚀 Make Batch Predictions", key="batch_predict_button"):
                try:
                    # Show progress
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    # Prepare data
                    batch_to_predict = batch_data.copy()
                    
                    status_text.text("Step 1/4: Converting to numeric values...")
                    progress_bar.progress(25)
                    
                    # Convert all columns to numeric, replacing errors with NaN
                    numeric_cols = batch_to_predict.columns
                    for col in numeric_cols:
                        batch_to_predict[col] = pd.to_numeric(batch_to_predict[col], errors='coerce')
                    
                    status_text.text("Step 2/4: Handling missing values...")
                    progress_bar.progress(40)
                    
                    # Check for NaN and fill with 0
                    nan_cols = batch_to_predict.columns[batch_to_predict.isna().any()].tolist()
                    if nan_cols:
                        st.warning(f"⚠️ Found {len(nan_cols)} columns with missing values. Filling with 0...")
                        batch_to_predict = batch_to_predict.fillna(0)
                    
                    status_text.text("Step 3/4: Aligning features...")
                    progress_bar.progress(60)
                    
                    # Add missing columns with 0
                    for col in features:
                        if col not in batch_to_predict.columns:
                            batch_to_predict[col] = 0
                    
                    # Select only the required features in the correct order
                    batch_to_predict = batch_to_predict[features]
                    
                    # Final NaN check
                    if batch_to_predict.isna().any().any():
                        batch_to_predict = batch_to_predict.fillna(0)
                    
                    status_text.text("Step 4/4: Making predictions...")
                    progress_bar.progress(75)
                    
                    # Scale features
                    batch_scaled = scaler.transform(batch_to_predict)
                    
                    # Make predictions
                    predictions = model.predict(batch_scaled)
                    probabilities = model.predict_proba(batch_scaled)
                    
                    progress_bar.progress(95)
                    
                    # Create results dataframe
                    results_df = batch_data.copy()
                    results_df['Churn_Probability_%'] = (probabilities[:, 1] * 100).round(2)
                    results_df['No_Churn_Probability_%'] = (probabilities[:, 0] * 100).round(2)
                    results_df['Predicted_Churn'] = predictions.astype(int)
                    results_df['Prediction'] = results_df['Predicted_Churn'].map({0: 'No Churn', 1: 'Churn'})
                    results_df['Risk_Level'] = results_df['Churn_Probability_%'].apply(
                        lambda x: '🔴 HIGH' if x > 60 else '🟡 MEDIUM' if x > 30 else '🟢 LOW'
                    )
                    
                    progress_bar.progress(100)
                    status_text.text("✅ Predictions complete!")
                    
                    st.markdown("---")
                    st.subheader("📊 Prediction Results Summary")
                    
                    # Summary statistics
                    col1, col2, col3, col4 = st.columns(4)
                    
                    high_risk = (results_df['Churn_Probability_%'] > 60).sum()
                    medium_risk = ((results_df['Churn_Probability_%'] > 30) & (results_df['Churn_Probability_%'] <= 60)).sum()
                    low_risk = (results_df['Churn_Probability_%'] <= 30).sum()
                    avg_churn_prob = results_df['Churn_Probability_%'].mean()
                    
                    with col1:
                        st.metric("🔴 High Risk", f"{high_risk} ({high_risk/len(results_df)*100:.1f}%)")
                    with col2:
                        st.metric("🟡 Medium Risk", f"{medium_risk} ({medium_risk/len(results_df)*100:.1f}%)")
                    with col3:
                        st.metric("🟢 Low Risk", f"{low_risk} ({low_risk/len(results_df)*100:.1f}%)")
                    with col4:
                        st.metric("📈 Avg Churn Prob", f"{avg_churn_prob:.2f}%")
                    
                    st.markdown("---")
                    st.subheader("Detailed Predictions")
                    
                    # Create display dataframe with key columns
                    display_cols = ['Churn_Probability_%', 'No_Churn_Probability_%', 'Prediction', 'Risk_Level']
                    if 'tenure' in results_df.columns:
                        display_cols = ['tenure', 'MonthlyCharges'] + display_cols
                    
                    display_df = results_df[display_cols].copy()
                    st.dataframe(display_df, use_container_width=True, height=400, hide_index=True)
                    
                    st.markdown("---")
                    st.subheader("💾 Export Results")
                    
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        # CSV export
                        results_csv = results_df.to_csv(index=False)
                        st.download_button(
                            label="📥 Full Results",
                            data=results_csv,
                            file_name="churn_predictions.csv",
                            mime="text/csv"
                        )
                    
                    with col2:
                        # High risk customers only
                        high_risk_df = results_df[results_df['Churn_Probability_%'] > 60]
                        if len(high_risk_df) > 0:
                            high_risk_csv = high_risk_df.to_csv(index=False)
                            st.download_button(
                                label="🚨 High Risk Only",
                                data=high_risk_csv,
                                file_name="high_risk_customers.csv",
                                mime="text/csv"
                            )
                        else:
                            st.info("ℹ️ No high-risk customers")
                    
                    with col3:
                        # Medium risk customers
                        medium_risk_df = results_df[(results_df['Churn_Probability_%'] > 30) & (results_df['Churn_Probability_%'] <= 60)]
                        if len(medium_risk_df) > 0:
                            medium_risk_csv = medium_risk_df.to_csv(index=False)
                            st.download_button(
                                label="⚠️ Medium Risk Only",
                                data=medium_risk_csv,
                                file_name="medium_risk_customers.csv",
                                mime="text/csv"
                            )
                    
                    # Visualization
                    st.markdown("---")
                    st.subheader("📈 Risk Distribution Analysis")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        # Risk level pie chart
                        import matplotlib.pyplot as plt
                        import matplotlib.patches as mpatches
                        
                        fig, ax = plt.subplots(figsize=(10, 7), facecolor='#f8f9fa')
                        ax.set_facecolor('#f8f9fa')
                        
                        sizes = [high_risk, medium_risk, low_risk]
                        labels = ['High Risk', 'Medium Risk', 'Low Risk']
                        colors = ['#f56565', '#ed8936', '#48bb78']
                        explode = (0.08, 0.03, 0) if high_risk > 0 else (0, 0, 0.03)
                        
                        # Create pie chart
                        wedges, texts, autotexts = ax.pie(
                            sizes,
                            labels=None,
                            autopct='%1.1f%%',
                            colors=colors,
                            startangle=90,
                            explode=explode,
                            textprops={'fontsize': 13, 'weight': 'bold', 'color': 'white'},
                            wedgeprops={'edgecolor': '#f8f9fa', 'linewidth': 3}
                        )
                        
                        # Style the percentage text
                        for autotext in autotexts:
                            autotext.set_color('white')
                            autotext.set_fontsize(12)
                            autotext.set_weight('bold')
                        
                        # Create professional legend with grey background
                        legend_labels = [
                            f'{labels[0]}: {sizes[0]} customers',
                            f'{labels[1]}: {sizes[1]} customers',
                            f'{labels[2]}: {sizes[2]} customers'
                        ]
                        legend = ax.legend(wedges, legend_labels, loc='center left', bbox_to_anchor=(1, 0, 0.5, 1),
                                 frameon=True, framealpha=0.95, fontsize=11, title='Risk Breakdown',
                                 title_fontsize=12, fancybox=True, shadow=True)
                        legend.get_frame().set_facecolor('#ffffff')
                        legend.get_frame().set_edgecolor('#cbd5e0')
                        legend.get_frame().set_linewidth(1.5)
                        
                        ax.set_title('Customer Risk Distribution', fontsize=18, fontweight='bold', 
                                   color='#1a202c', pad=20)
                        
                        plt.tight_layout()
                        st.pyplot(fig)
                    
                    with col2:
                        # Churn probability histogram
                        fig, ax = plt.subplots(figsize=(10, 7), facecolor='#f8f9fa')
                        ax.set_facecolor('#f8f9fa')
                        
                        # Create histogram
                        n, bins, patches = ax.hist(results_df['Churn_Probability_%'], bins=25, 
                                                  color='#4a5568', edgecolor='#f8f9fa', alpha=0.85, linewidth=1.5)
                        
                        # Color bars by threshold with grey theme
                        for i, patch in enumerate(patches):
                            if bins[i] >= 60:
                                patch.set_facecolor('#f56565')
                            elif bins[i] >= 30:
                                patch.set_facecolor('#ed8936')
                            else:
                                patch.set_facecolor('#4a5568')
                            patch.set_edgecolor('#f8f9fa')
                            patch.set_linewidth(1.5)
                        
                        # Add threshold lines with grey accents
                        ax.axvline(30, color='#ed8936', linestyle='--', linewidth=2.5, 
                                  label='Medium Risk (30%)', alpha=0.9)
                        ax.axvline(60, color='#f56565', linestyle='--', linewidth=2.5, 
                                  label='High Risk (60%)', alpha=0.9)
                        
                        ax.set_xlabel('Churn Probability (%)', fontsize=13, fontweight='600', color='#1a202c')
                        ax.set_ylabel('Number of Customers', fontsize=13, fontweight='600', color='#1a202c')
                        ax.set_title('Churn Probability Distribution', fontsize=18, fontweight='bold', 
                                    color='#1a202c', pad=20)
                        
                        # Style the legend
                        legend = ax.legend(loc='upper right', frameon=True, framealpha=0.95, fontsize=11,
                                 edgecolor='#cbd5e0', fancybox=True, shadow=True)
                        legend.get_frame().set_facecolor('#ffffff')
                        legend.get_frame().set_edgecolor('#cbd5e0')
                        legend.get_frame().set_linewidth(1.5)
                        
                        # Grid styling with grey
                        ax.grid(True, alpha=0.15, linestyle='--', linewidth=0.7, color='#cbd5e0')
                        ax.set_axisbelow(True)
                        
                        # Style spines with grey
                        for spine in ax.spines.values():
                            spine.set_edgecolor('#cbd5e0')
                            spine.set_linewidth(1.5)
                        
                        # Style ticks
                        ax.tick_params(colors='#4a5568', which='both', labelsize=10)
                        
                        plt.tight_layout()
                        st.pyplot(fig)
                    
                except Exception as e:
                    st.error(f"❌ Error during prediction: {str(e)}")
                    st.info("**Troubleshooting:** \n- Ensure all values are numeric \n- Fill empty cells with 0 \n- Check column names match the template")
                
        except Exception as e:
            st.error(f"Error reading file: {str(e)}")
            st.info("Please ensure your file is a valid CSV format with numeric values.")

# Footer
st.markdown("""
<div style='text-align: center; padding: 2.5rem; margin-top: 4rem; border-top: 2px solid #e2e8f0; background: linear-gradient(180deg, transparent 0%, rgba(203, 213, 224, 0.05) 100%);'>
    <p style='color: #718096; font-size: 0.95rem; margin: 0.5rem 0; font-weight: 500;'>
        🚀 <strong style="color: #2d3748;">Telecom Churn Predictor</strong> | Enterprise Analytics Platform
    </p>
    <p style='color: #a0aec0; font-size: 0.85rem; margin: 0.5rem 0;'>
        Data Source: Kaggle Telecom Customer Churn | Model: Logistic Regression (80.7% Accuracy)
    </p>
    <p style='color: #cbd5e0; font-size: 0.8rem; margin-top: 1rem; font-weight: 300;'>
        © 2026 | Powered by Streamlit & scikit-learn
    </p>
</div>
""", unsafe_allow_html=True)