#!/usr/bin/env python3
"""
Training script for the Telecom Churn Predictor.
Run this to train the ML model.
"""

import subprocess
import sys
import os

def main():
    # Get the src directory path
    src_path = os.path.join(os.path.dirname(__file__), 'src')
    
    print("=" * 60)
    print("TELECOM CHURN PREDICTOR - MODEL TRAINING")
    print("=" * 60)
    
    # Train the model
    print("\n[1/2] Training the model...")
    print("-" * 60)
    subprocess.run([
        sys.executable, 
        os.path.join(src_path, 'train_model.py')
    ], cwd=src_path)
    
    # Evaluate the model
    print("\n[2/2] Evaluating the model...")
    print("-" * 60)
    subprocess.run([
        sys.executable, 
        os.path.join(src_path, 'evaluate_model.py')
    ], cwd=src_path)
    
    print("\n" + "=" * 60)
    print("✅ Training complete!")
    print("=" * 60)
    print("\nYou can now run the web app with:")
    print("  python run_app.py")
    print("\nOr manually with:")
    print("  python -m streamlit run app/app.py")
    print("=" * 60)

if __name__ == '__main__':
    main()
