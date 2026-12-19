# UPI Fraud Detection System

Machine learning project that detects fraudulent UPI-style transactions
and serves predictions through a Streamlit web app.

## Live Demo
[Add your Streamlit link here]

## Problem
Fraud is extremely rare (~0.1% of transactions), so accuracy is misleading.
This project focuses on recall and precision for the fraud class.

## Approach
1. Filtered TRANSFER and CASH_OUT transactions (only types with fraud)
2. Feature engineering: hour of day, balance error features
3. Handled class imbalance using SMOTE
4. Trained and evaluated XGBoost classifier
5. Deployed as a Streamlit app

## Results
- Fraud precision: XX
- Fraud recall: XX
- F1-score: XX

## Tech Stack
Python, Pandas, scikit-learn, imbalanced-learn, XGBoost, Streamlit

## Run locally
pip install -r requirements.txt
python train.py
streamlit run app.py

## Dataset
PaySim synthetic financial dataset (Kaggle). Not included due to size.