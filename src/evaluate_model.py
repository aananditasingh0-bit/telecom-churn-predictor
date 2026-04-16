import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc, roc_auc_score
)
from data_preprocessing import load_data, clean_data

def load_model_artifacts(model_path='../models/model.pkl', 
                         scaler_path='../models/scaler.pkl',
                         features_path='../models/feature_columns.pkl'):
    """Load trained model and preprocessing artifacts"""
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    features = joblib.load(features_path)
    return model, scaler, features

def evaluate_model(y_true, y_pred, y_pred_proba=None):
    """Calculate evaluation metrics"""
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1': f1_score(y_true, y_pred, zero_division=0)
    }
    
    if y_pred_proba is not None:
        metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba)
    
    return metrics

def plot_confusion_matrix(y_true, y_pred, save_path=None):
    """Plot confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def plot_roc_curve(y_true, y_pred_proba, save_path=None):
    """Plot ROC curve"""
    fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend(loc="lower right")
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def main():
    """Main evaluation pipeline"""
    
    # Load data
    print("Loading data...")
    df = load_data('../data/raw/telco_churn.csv')
    df = clean_data(df)
    
    from sklearn.model_selection import train_test_split
    
    # Prepare data
    X = df.drop('Churn', axis=1)
    y = df['Churn']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Load model and scaler
    print("Loading model artifacts...")
    model, scaler, features = load_model_artifacts()
    
    # Scale test data
    X_test_scaled = scaler.transform(X_test)
    
    # Make predictions
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    
    # Evaluate
    print("\n" + "="*50)
    print("MODEL EVALUATION RESULTS")
    print("="*50)
    
    metrics = evaluate_model(y_test, y_pred, y_pred_proba)
    
    for metric_name, metric_value in metrics.items():
        print(f"{metric_name.upper():12s}: {metric_value:.4f}")
    
    print("\n" + "-"*50)
    print("CLASSIFICATION REPORT")
    print("-"*50)
    print(classification_report(y_test, y_pred, target_names=['No Churn', 'Churn']))
    
    # Create visualizations directory if it doesn't exist
    import os
    os.makedirs('../visualizations', exist_ok=True)
    
    # Generate plots
    print("\nGenerating evaluation plots...")
    plot_confusion_matrix(y_test, y_pred, '../visualizations/confusion_matrix.png')
    plot_roc_curve(y_test, y_pred_proba, '../visualizations/roc_curve.png')
    
    print("Plots saved to ../visualizations/")
    
    return metrics

if __name__ == "__main__":
    main()