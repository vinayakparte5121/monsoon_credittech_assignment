# Credit Risk Prediction - Monsoon CreditTech Assignment

## Project Overview

This project focuses on predicting customer credit risk using historical credit bureau information.

The solution includes:

- Data ingestion and preprocessing
- Exploratory Data Analysis (EDA)
- Feature engineering from bureau tradelines and enquiries
- Machine Learning model development
- Hyperparameter tuning
- Final prediction generation for submission

The project was developed as part of the **Monsoon CreditTech Senior Data Scientist Assignment**.

---

# Project Structure

```text
code/
│
├── src/
│   ├── __init__.py
│   └── utils.py
│
├── notebooks/
│   ├── zipfile_download_and_extract.ipynb
│   ├── eda_and_feature_engineering.ipynb
│   ├── model_training_and_selection.ipynb
│   ├── random_forest_experiments.ipynb
│   └── logistic_regression_experiments.ipynb
│
├── data/
│   └── senior_ds_test/
│
├── modeling_data/
│   ├── train_features.parquet
│   └── test_features.parquet
│
├── output_files/
│   ├── final_model.pkl
│   ├── random_gridsearch_1.pkl
│   └── random_gridsearch_2.pkl
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

# Problem Statement

The objective is to predict the likelihood of credit default using:

- Customer bureau account history
- Enquiry behavior
- Loan exposure patterns
- Overdue information
- Credit utilization signals

The final model outputs prediction probabilities for unseen customers.

---

# Dataset Description

The project uses three major datasets:

## 1. Train/Test Flag Data

Contains:
- Unique customer identifier (`uid`)
- Target variable for training

## 2. Accounts Data

Contains:
- Loan details
- Loan amount
- Open/close dates
- Credit type
- Overdue amounts

## 3. Enquiry Data

Contains:
- Historical enquiry behavior
- Enquiry amount
- Enquiry type
- Enquiry date

---

# Feature Engineering

A custom feature engineering pipeline was developed inside `src/utils.py`.

Key engineered features include:

## Aggregation Features

- Total loan amount
- Mean loan amount
- Maximum overdue amount
- Number of active loans
- Loan age statistics

## Behavioral Features

- Overdue ratio
- Loan age stability
- Average overdue per loan
- Loan amount per active account
- Enquiry-to-overdue ratios

## Encoded Features

One-hot encoding of:
- Credit types
- Enquiry types

## Log Transformed Features

Applied to highly skewed financial variables.

---

# Modeling Approach

The following models were evaluated:

- Logistic Regression
- Random Forest Classifier
- XGBoost Classifier

## Validation Strategy

- Stratified K-Fold Cross Validation
- ROC-AUC evaluation metric

## Hyperparameter Optimization

- RandomizedSearchCV

XGBoost achieved the best cross-validation ROC-AUC score and was selected as the final production model.

---

# Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Matplotlib
- Seaborn
- Joblib
- Gdown

---

# Installation

## Clone Repository

```bash
git clone https://github.com/vinayakparte5121/monsoon_credittech_assignment.git
cd monsoon_credittech_assignment
```

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

# Running the Project

## 1. Download Dataset

Run:

```bash
jupyter notebook
```

Open:

```text
notebooks/zipfile_download_and_extract.ipynb
```

This notebook downloads and extracts the dataset.

---

## 2. Run Feature Engineering

Open:

```text
notebooks/eda_and_feature_engineering.ipynb
```

This notebook:
- Performs EDA
- Generates engineered features
- Saves processed parquet files

Generated files:
- `modeling_data/train_features.parquet`
- `modeling_data/test_features.parquet`

---

## 3. Train Models

Open:

```text
notebooks/model_training_and_selection.ipynb
```

This notebook:
- Trains ML models
- Performs hyperparameter tuning
- Saves final trained models

Generated files:
- `output_files/random_gridsearch_1.pkl`
- `output_files/random_gridsearch_2.pkl`
- `output_files/final_model.pkl`

---

# Final Submission

Prediction file is generated at:

```text
data/senior_ds_test/data/final_submission/
```

---

# Key Highlights

- Modular project structure
- Reusable feature engineering pipeline
- Proper path handling using `pathlib`
- Industry-style organization
- Clean separation between:
  - source code
  - notebooks
  - artifacts
  - datasets

---

# Author

Vinayak Parte