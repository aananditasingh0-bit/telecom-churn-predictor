import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import joblib
import os
from data_preprocessing import load_data, clean_data, preprocess_data

def train_model(X_train, y_train, model_type='logistic'):
    """Train the model"""
    if model_type == 'logistic':
        model = LogisticRegression(max_iter=1000, random_state=42)
    elif model_type == 'random_forest':
        model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    else:
        raise ValueError("model_type should be 'logistic' or 'random_forest'")
    
    model.fit(X_train, y_train)
    return model

def main():
    """Main training pipeline"""
    
    # Create models directory if it doesn't exist
    os.makedirs('../models', exist_ok=True)
    
    # Load and preprocess data
    print("Loading data...")
    df = load_data('../data/raw/telco_churn.csv')
    
    print("Cleaning data...")
    df = clean_data(df)
    
    # Save cleaned data
    os.makedirs('../data/processed', exist_ok=True)
    df.to_csv('../data/processed/clean_data.csv', index=False)
    
    # Separate features and target
    X = df.drop('Churn', axis=1)
    y = df['Churn']
    
    print(f"Feature shape: {X.shape}")
    print(f"Target distribution:\n{y.value_counts()}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Fit scaler on training data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train model
    print("Training Logistic Regression model...")
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_scaled, y_train)
    
    # Save model and scaler
    joblib.dump(model, '../models/model.pkl')
    joblib.dump(scaler, '../models/scaler.pkl')
    joblib.dump(X.columns, '../models/feature_columns.pkl')
    
    # Evaluate on test set
    train_score = model.score(X_train_scaled, y_train)
    test_score = model.score(X_test_scaled, y_test)
    
    print(f"\nModel trained successfully!")
    print(f"Training accuracy: {train_score:.4f}")
    print(f"Test accuracy: {test_score:.4f}")
    
    return model, scaler, X.columns

if __name__ == "__main__":
    main()