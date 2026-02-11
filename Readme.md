# Credit Card Fraud Detection using Machine Learning

## Overview
This project builds a machine learning pipeline to detect fraudulent credit card transactions using a highly imbalanced dataset.

The solution integrates preprocessing and a RandomForest model into a single Scikit-learn Pipeline to ensure reproducibility and deployment readiness.

## Dataset
- Source: Kaggle Credit Card Fraud Detection Dataset
- Features: Transaction time, amount, anonymized PCA-based features
- Target: Class (0 = genuine, 1 = fraud)

## Tech Stack
- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Streamlit (for UI)

## Machine Learning Approach
- Handled class imbalance using `class_weight="balanced"`
- Standardized numerical features (Amount, Time)
- Used ColumnTransformer for preprocessing
- Built an end-to-end Pipeline for training and inference

## Model
RandomForestClassifier

## Results
Accuracy: 1.00  
Precision: 0.99  
Recall: 0.72  

Confusion Matrix:
[[56863, 1],
 [27, 71]]

## Dataset

The dataset is too large to upload to GitHub.

Download from:
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Place the file inside:

Database/creditcard.csv

## How to Run

1. Install dependencies  
   `pip install -r requirements.txt`

2. Launch the app  
   `streamlit run app.py`

## Output
- Trained model pipeline saved as: `model_pipeline.pkl`

## Author
Nikhil Sharma  
Machine Learning Enthusiast | Aspiring ML Engineer
