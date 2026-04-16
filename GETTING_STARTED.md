# 🚀 Getting Started Guide

A comprehensive step-by-step guide to set up and run the Telecom Churn Predictor on your local machine.

---

## 📋 Prerequisites

Before you begin, ensure you have the following installed:

- **Python:** 3.8 or higher
  - [Download Python](https://www.python.org/downloads/)
  - Verify: `python --version`

- **pip:** Package installer for Python (usually comes with Python)
  - Verify: `pip --version`

- **Git:** For cloning the repository (optional)
  - [Download Git](https://git-scm.com/download/)
  - Verify: `git --version`

---

## 🔧 Installation Steps

### Step 1: Clone the Repository

```bash
# Using HTTPS
git clone https://github.com/YOUR-USERNAME/telecom-churn-predictor.git
cd telecom-churn-predictor

# Or download as ZIP and extract
```

### Step 2: Create a Virtual Environment (Recommended)

Creating a virtual environment isolates project dependencies:

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**
```bash
python -m venv venv
venv\Scripts\activate.bat
```

**macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

After activation, you should see `(venv)` in your terminal prompt.

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

This installs all required packages:
- pandas (data processing)
- numpy (numerical computing)
- scikit-learn (machine learning)
- streamlit (web interface)
- matplotlib & seaborn (visualizations)
- jupyter (notebooks)
- joblib (serialization)

**Installation time:** ~2-5 minutes depending on internet speed

### Step 4: Verify Installation

```bash
python -c "import pandas; import sklearn; import streamlit; print('✓ All dependencies installed!')"
```

---

## 📚 Usage Overview

### Option A: Train a New Model (Advanced)

If you want to retrain the model with the existing data:

```bash
# Navigate to src directory
cd src

# Run training pipeline
python train_model.py

# Run evaluation
python evaluate_model.py

# Return to root
cd ..
```

**Expected output:**
```
Loading data from ../data/raw/telco_churn.csv...
Cleaning data...
Feature shape after preprocessing: (7043, 30)
Training Logistic Regression model...
Model trained successfully!

Training Accuracy: 0.8060
Test Accuracy: 0.8070

✓ Model saved to ../models/model.pkl
✓ Scaler saved to ../models/scaler.pkl
✓ Features saved to ../models/feature_columns.pkl
```

### Option B: Use Pre-trained Model (Recommended)

The repository includes pre-trained models, so you can skip training and go straight to predictions.

---

## 💻 Launch the Web Application

### Start Streamlit Server

```bash
streamlit run app/app.py
```

**Output:**
```
  You can now view your Streamlit app in your browser.

  Local URL: http://localhost:8501
  Network URL: http://192.168.x.x:8501
```

### Access the Application

1. **Open your browser** and navigate to `http://localhost:8501`
2. The Streamlit interface will load automatically
3. Select pages from the sidebar navigation

### Application Pages

#### 🏠 Home Page
- Overview of the project
- Key features and business impact
- Dataset statistics
- Getting started instructions

#### 🔮 Predict Churn
- **Single Prediction:** Input customer details and get churn probability
- **Interactive Input:** Use sliders and dropdowns for easy data entry
- **Real-time Results:** See prediction with confidence score
- **Risk Level:** Visual indicator (LOW/MEDIUM/HIGH)
- **Recommendations:** Actionable insights based on prediction

#### 📊 Data Overview
- Dataset size and structure
- Churn rate statistics
- Feature distributions
- Data preview tables
- Data quality checks

#### 📈 Model Performance
- Model architecture details
- Performance metrics (Accuracy, Precision, Recall, F1, AUC-ROC)
- Confusion matrix visualization
- ROC curve plot
- Classification report

#### 📁 Batch Prediction
- Upload CSV file with multiple customer records
- Get predictions for all customers at once
- Download results as CSV
- Performance metrics summary

---

## 📝 Making Predictions

### Single Customer Prediction in Web App

1. Navigate to **🔮 Predict Churn** page
2. Fill in customer details:
   - **Tenure (months):** 0-72
   - **Monthly Charges:** $0-$120
   - **Total Charges:** $0-$10,000
   - **Contract Type:** Month-to-month, One year, Two year
   - **Internet Service:** DSL, Fiber, No
   - **Services:** Toggle each service (Phone, Internet, Security, etc.)

3. Click **"🔮 Predict Churn"** button
4. View results:
   - Churn Probability: 0-100%
   - Risk Level: LOW / MEDIUM / HIGH
   - Actionable Recommendations

### Batch Prediction via CSV

1. Prepare CSV file with customer data
   - Required columns: tenure, MonthlyCharges, TotalCharges, etc.
   - Must match training data structure

2. Navigate to **📁 Batch Prediction**
3. Upload your CSV file
4. View predictions table
5. Download results as CSV

**Example CSV (batch_input.csv):**
```csv
tenure,MonthlyCharges,TotalCharges,Contract,InternetService,PhoneService,OnlineSecurity,TechSupport
12,50.25,603.25,Month-to-month,Fiber,Yes,No,No
24,65.50,1572.00,One year,DSL,Yes,Yes,Yes
6,89.99,539.94,Month-to-month,Fiber,No,No,Yes
```

---

## 🐍 Using the Model Programmatically

### Python Script Example

```python
import pandas as pd
import joblib
from pathlib import Path

# Load models
model_path = Path('models') / 'model.pkl'
scaler_path = Path('models') / 'scaler.pkl'
features_path = Path('models') / 'feature_columns.pkl'

model = joblib.load(model_path)
scaler = joblib.load(scaler_path)
feature_columns = joblib.load(features_path)

# Prepare customer data
customer_data = pd.DataFrame({
    'tenure': [12],
    'MonthlyCharges': [50.0],
    'TotalCharges': [600.0],
    # ... add all other required features
})

# Ensure columns match training data
customer_data = customer_data[feature_columns]

# Scale features
customer_scaled = scaler.transform(customer_data)

# Get prediction
churn_probability = model.predict_proba(customer_scaled)[0][1]
is_churned = model.predict(customer_scaled)[0]

print(f"Churn Probability: {churn_probability:.2%}")
print(f"Predicted Churn: {'Yes' if is_churned else 'No'}")
```

---

## 📓 Exploratory Data Analysis

View the Jupyter notebook for in-depth data exploration:

```bash
jupyter notebook notebooks/churn_analysis.ipynb
```

The notebook includes:
- Dataset overview and statistics
- Feature distributions and visualizations
- Correlation analysis
- Churn patterns and insights
- Feature engineering details

---

## 🐛 Troubleshooting

### Issue: "pip: command not found"
**Solution:** 
- Ensure Python is in your PATH
- Use `python -m pip` instead of `pip`

### Issue: "ModuleNotFoundError: No module named 'streamlit'"
**Solution:**
```bash
pip install --upgrade streamlit
```

### Issue: Streamlit app won't start
**Solution:**
1. Check port 8501 is not in use
2. Try specifying a different port: `streamlit run app/app.py --server.port 8502`

### Issue: "Model not found" error
**Solution:**
- Ensure you're running from the project root directory
- Run `python train.py` to train a new model

### Issue: "Feature column mismatch"
**Solution:**
- Check that your input CSV has all required columns
- Run the training pipeline to regenerate feature_columns.pkl

---

## 📊 System Requirements

| Component | Requirement |
|-----------|------------|
| Python | 3.8+ |
| RAM | 2GB minimum (4GB recommended) |
| Disk | 500MB for dataset and models |
| OS | Windows, macOS, Linux |
| Browser | Any modern browser (Chrome, Firefox, Safari, Edge) |

---

## 🔄 Updating the Repository

To stay updated with the latest changes:

```bash
# Pull latest changes
git pull origin main

# Reinstall dependencies (in case requirements changed)
pip install -r requirements.txt --upgrade
```

---

## 📚 Next Steps

1. **Explore the Data:** Check out the Jupyter notebook
2. **Make Predictions:** Use the web app or Python script
3. **Understand the Model:** Review README.md for model details
4. **Contribute:** See CONTRIBUTING.md for contribution guidelines

---

## ❓ Need Help?

- **Documentation:** Check README.md for comprehensive details
- **Issues:** Report bugs on GitHub Issues
- **Discussions:** Ask questions in GitHub Discussions
- **Email:** Contact the project maintainer

---

**Happy predicting! 🎯**
