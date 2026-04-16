# 📞 Telecom Customer Churn Predictor

[![Python Version](https://img.shields.io/badge/python-3.8%2B-blue)](https://www.python.org/downloads/)
[![Machine Learning](https://img.shields.io/badge/ML-Scikit--Learn-orange)](https://scikit-learn.org/)
[![Web Framework](https://img.shields.io/badge/Web-Streamlit-red)](https://streamlit.io/)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A **production-ready machine learning application** that predicts customer churn for telecom companies using advanced data preprocessing, model training, and an intuitive web-based interface. Built with **Python, scikit-learn, and Streamlit**.

---

## 🎯 Project Overview

**Purpose:** Predict which customers are likely to churn (stop using the service) to enable targeted retention campaigns and reduce customer loss.

**Business Impact:** 
- Reducing customer churn by just **5%** can increase profits by **25-95%** in competitive service industries
- Early identification of at-risk customers enables proactive retention strategies
- Optimization of marketing budgets and resource allocation

### ✨ Key Features

| Feature | Description |
|---------|-------------|
| 🧹 **Data Preprocessing** | Automated cleaning, normalization, and feature engineering |
| 🤖 **ML Model** | Logistic Regression with ~81% accuracy |
| 📊 **Evaluation Metrics** | Precision, recall, F1-score, ROC-AUC curves |
| 💻 **Web Interface** | Professional Streamlit dashboard for predictions |
| 👤 **Single Prediction** | Make predictions for individual customers |
| 📈 **Batch Prediction** | Process multiple customers at once |
| 📉 **Data Visualizations** | Confusion matrix, ROC curves, feature importance |
| 📓 **EDA Notebook** | Comprehensive exploratory data analysis |

---

## 📁 Project Structure

```
telecom-churn-predictor/
│
├── 📄 README.md                      # Project documentation (this file)
├── 📄 GETTING_STARTED.md             # Setup and installation guide
├── 📄 CONTRIBUTING.md                # Contribution guidelines
├── 📄 LICENSE                        # MIT License
├── 📋 requirements.txt               # Python dependencies
│
├── 📂 app/
│   └── app.py                        # Streamlit web application (main interface)
│
├── 📂 data/
│   ├── raw/
│   │   └── telco_churn.csv           # Original dataset (7,043 customers)
│   └── processed/
│       └── clean_data.csv            # Cleaned & preprocessed data
│
├── 📂 src/                           # Source code for ML pipeline
│   ├── data_preprocessing.py         # Data cleaning & feature engineering
│   ├── train_model.py                # Model training pipeline
│   └── evaluate_model.py             # Model evaluation & metrics
│
├── 📂 models/                        # Trained model artifacts
│   ├── model.pkl                     # Trained Logistic Regression model
│   ├── scaler.pkl                    # Feature standardization scaler
│   └── feature_columns.pkl           # Feature column names
│
├── 📂 visualizations/                # Generated plots and charts
│   ├── confusion_matrix.png          # Model confusion matrix visualization
│   └── roc_curve.png                 # ROC-AUC curve
│
├── 📂 notebooks/                     # Jupyter notebooks
│   └── churn_analysis.ipynb          # Exploratory Data Analysis (EDA)
│
├── 📂 sql/                           # Database queries
│   └── queries.sql                   # SQL queries for data extraction
│
└── 📂 .streamlit/
    └── config.toml                   # Streamlit configuration
```

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the Model

```bash
cd src
python train_model.py
```

**Output:**
```
Loading data...
Cleaning data...
Feature shape: (7043, 30)
Training Logistic Regression model...
Model trained successfully!
Training accuracy: 0.8060
Test accuracy: 0.8070
```

### 3. Evaluate the Model

```bash
python evaluate_model.py
```

**Output:**
```
MODEL EVALUATION RESULTS
==================================================
ACCURACY    : 0.8070
PRECISION   : 0.6584
RECALL      : 0.5668
F1          : 0.6092
ROC_AUC     : 0.8416
```

### 4. Launch the Web Application

```bash
cd ..
python -m streamlit run app/app.py
```

The application will open at `http://localhost:8501`

## 💻 Using the Web Application

### Predict Page
1. **Input Customer Details:**
   - Tenure (months)
   - Monthly charges
   - Total charges
   - Contract type
   - Service preferences (Internet, Phone, Security, etc.)

2. **Get Prediction:**
   - Click "🔮 Predict Churn" button
   - View churn probability percentage
   - See risk level (LOW, MEDIUM, HIGH)
   - Receive actionable insights

### Data Overview Page
- View dataset statistics
- Check churn rate and retention rate
- Preview customer records
- Analyze feature information

### Model Performance Page
- View model type and configuration
- Check evaluation metrics
- Review confusion matrix
- Analyze ROC curve

### Batch Prediction Page
- Upload CSV files with customer data
- Make predictions for multiple customers at once

## 📈 Model Performance

### Model Specifications
- **Algorithm:** Logistic Regression
- **Training/Test Split:** 80/20
- **Feature Scaling:** StandardScaler normalization
- **Features:** 30 (after one-hot encoding)
- **Training Samples:** 5,628
- **Test Samples:** 1,409

### Performance Metrics

| Metric | Value |
|--------|-------|
| Accuracy | 80.70% |
| Precision | 65.84% |
| Recall | 56.68% |
| F1-Score | 60.92% |
| ROC-AUC | 84.16% |

### Classification Report

```
              precision    recall  f1-score   support
    No Churn       0.85      0.89      0.87      1035
       Churn       0.66      0.57      0.61       374
    accuracy                           0.81      1409
```

**Interpretation:**
- The model correctly identifies 81% of all customers
- For customers who churn: 66% of positive predictions are correct (precision)
- For actual churners: 57% are identified by the model (recall)
- ROC-AUC of 0.84 indicates good discrimination ability

## 🔍 Dataset Details

**Source:** Kaggle - Telecom Customer Churn Dataset

**Size:** 7,043 customers × 21 features

### Key Features
- **Demographics:** Gender, Senior Citizen, Partner, Dependents
- **Tenure:** Months as a customer
- **Services:** Internet (DSL/Fiber), Phone, Security, Backup, Tech Support, Streaming
- **Billing:** Monthly Charges, Total Charges
- **Contract:** Month-to-month, One year, Two year
- **Payment:** Electronic check, Mailed check, Bank transfer, Credit card
- **Target:** Churn (Yes/No)

**Churn Distribution:**
- No Churn: 5,174 (73.5%)
- Churn: 1,869 (26.5%)

## 🛠️ Technical Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.x |
| ML Framework | scikit-learn |
| Data Processing | pandas, numpy |
| Web Interface | Streamlit |
| Visualization | matplotlib, seaborn |
| Serialization | joblib |

## 📝 Data Preprocessing Pipeline

1. **Load Data:** Read CSV from `data/raw/telco_churn.csv`
2. **Drop Irrelevant:** Remove customer ID
3. **Type Conversion:** Convert TotalCharges to numeric
4. **Handle Missing:** Fill NaN with median values
5. **Encode Target:** Convert Churn to binary (0/1)
6. **One-Hot Encoding:** Convert categorical variables to numeric
7. **Feature Scaling:** Apply StandardScaler to numerical features
8. **Save Artifacts:** Store scaler and feature names for predictions

## 🔄 Model Training Pipeline

1. **Load Cleaned Data**
2. **Split Data:** 80% train, 20% test (stratified)
3. **Scale Features:** Fit scaler on training data
4. **Train Model:** Logistic Regression with max_iter=1000
5. **Save Artifacts:** Model, scaler, and feature columns
6. **Evaluate:** Calculate accuracy on test set

## 📊 Making Predictions

### Single Customer
```python
# Input customer features
input_data = pd.DataFrame({
    'tenure': [12],
    'MonthlyCharges': [50.0],
    # ... other features
})

# Scale features
input_scaled = scaler.transform(input_data)

# Get prediction
probability = model.predict_proba(input_scaled)[0][1]  # Churn probability
```

### Batch Processing
Upload a CSV file with multiple customers to get predictions for all at once.

## 🎯 Use Cases

1. **Retention Campaigns:** Identify high-risk customers for targeted outreach
2. **Customer Segmentation:** Segment by churn risk level
3. **Resource Allocation:** Focus retention efforts on high-value at-risk customers
4. **Pricing Strategy:** Analyze churn patterns by price/contract type
5. **Service Improvements:** Identify service gaps driving churn

## 🔐 Feature Importance Insights

Common churn drivers in telecom:
- Month-to-month contracts (higher flexibility = higher churn)
- Electronic check payment method
- Lack of protection services (Online Security, Tech Support)
- Higher tenure sometimes correlates with churn (legacy customers)
- No internet service adoption

## 🚨 Limitations & Considerations

1. **Model Bias:** Lower recall (57%) means some churners are missed
2. **Data Recency:** Model trained on fixed dataset; needs retraining with new data
3. **Feature Coverage:** Limited to available features; missing behavioral/interaction data
4. **Causation vs Correlation:** Model identifies patterns, not root causes
5. **Business Context:** Always combine predictions with domain expertise

## 📈 Improving the Model

Potential enhancements:
- Collect more features (customer service interactions, complaints)
- Try ensemble methods (Random Forest, Gradient Boosting)
- Address class imbalance (more churners in training)
- Add temporal features (seasonal patterns)
- Implement SHAP for feature importance analysis

## 🔄 Retraining the Model

When new data arrives:
```bash
# Update data/raw/telco_churn.csv with new data
# Then retrain:
cd src
python train_model.py
python evaluate_model.py
```

The new model will be saved automatically, and the web app will use it immediately.

## 🐛 Troubleshooting

### Model Not Found Error
```
Error: Models not found. Please train the model first.
```
**Solution:** Run `python src/train_model.py` from the project root directory

### Port Already in Use
```
Address already in use. Port 8501 is in use.
```
**Solution:** Specify a different port:
```bash
streamlit run app/app.py --server.port 8502
```

### Import Errors
```
ModuleNotFoundError: No module named 'pandas'
```
**Solution:** Install dependencies:
```bash
pip install -r requirements.txt
```

## 📚 Resources

- [Kaggle Dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- [scikit-learn Documentation](https://scikit-learn.org/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Logistic Regression](https://en.wikipedia.org/wiki/Logistic_regression)

## 📄 License

This project is open source and available for educational and commercial use.

## 👤 Author

Created as a comprehensive ML project demonstrating end-to-end data science workflow.

---

**Last Updated:** April 2026  
**Model Version:** 1.0  
**Dataset Version:** v1.0
