import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
import os

def load_data(path):
    """Load data from CSV file"""
    df = pd.read_csv(path)
    return df

def clean_data(df):
    """Clean and preprocess data for model training"""
    df = df.copy()
    
    # Drop customer ID as it's not useful for prediction
    if 'customerID' in df.columns:
        df = df.drop('customerID', axis=1)
    
    # Convert TotalCharges to numeric, handling non-numeric values
    if 'TotalCharges' in df.columns:
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
        # Fill missing values with median
        df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())
    
    # Handle target variable (Churn)
    if 'Churn' in df.columns:
        df['Churn'] = (df['Churn'] == 'Yes').astype(int)
    
    # Identify categorical and numerical columns
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
    
    if 'Churn' in numerical_cols:
        numerical_cols.remove('Churn')
    
    # Check for NaN in numerical columns and fill with median
    for col in numerical_cols:
        if df[col].isna().sum() > 0:
            df[col] = df[col].fillna(df[col].median())
    
    # Convert categorical variables to numeric using one-hot encoding
    df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
    
    # Final NaN check and fill with 0
    df = df.fillna(0)
    
    return df

def preprocess_data(df, scale=True, scaler=None, fit_scaler=True):
    """
    Preprocess data including scaling
    
    Parameters:
    - df: DataFrame to preprocess
    - scale: Whether to apply scaling
    - scaler: Fitted scaler object (if not fitting a new one)
    - fit_scaler: Whether to fit the scaler on this data
    """
    df = df.copy()
    
    if scale:
        if fit_scaler and scaler is None:
            scaler = StandardScaler()
            numerical_features = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
            if 'Churn' in numerical_features:
                numerical_features.remove('Churn')
            df[numerical_features] = scaler.fit_transform(df[numerical_features])
        elif scaler is not None:
            numerical_features = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
            if 'Churn' in numerical_features:
                numerical_features.remove('Churn')
            df[numerical_features] = scaler.transform(df[numerical_features])
    
    return df, scaler

if __name__ == "__main__":
    # Load and preprocess data
    df = load_data('../data/raw/telco_churn.csv')
    df = clean_data(df)
    
    # Create processed directory if it doesn't exist
    os.makedirs('../data/processed', exist_ok=True)
    
    # Save cleaned data
    df.to_csv('../data/processed/clean_data.csv', index=False)
    print(f"Data preprocessing complete. Shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    print(f"\nTarget variable distribution:\n{df['Churn'].value_counts()}")