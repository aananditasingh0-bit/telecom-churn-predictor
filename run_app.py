#!/usr/bin/env python3
"""
Launcher script for the Telecom Churn Predictor web app.
Run this to start the Streamlit application.
"""

import subprocess
import sys
import os

def main():
    # Set environment variable to suppress email prompt
    os.environ['STREAMLIT_LOGGER_LEVEL'] = 'error'
    
    # Change to app directory
    app_path = os.path.join(os.path.dirname(__file__), 'app', 'app.py')
    
    # Run streamlit
    subprocess.run([
        sys.executable, '-m', 'streamlit', 'run', app_path
    ])

if __name__ == '__main__':
    main()
