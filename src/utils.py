import os
import json
from pathlib import Path
from typing import List
import joblib
import gdown
import zipfile

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import RandomizedSearchCV

# Global Pandas Configurations
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)

ZIP_URL = "https://drive.google.com/file/d/152PXuKYuKXvzAg1DT2s5ZCcStC5iezzi/view?usp=sharing"

# Submission file path
SUBMISSION_FILE_NAME = "final_submission_vinayak_parte.csv"

SUBMISSION_PATH = (
    Path("../data")
    / "senior_ds_test"
    / "data"
    / "final_submission"
    / SUBMISSION_FILE_NAME)

# CREATE DIRECTORY IF NOT EXISTS
SUBMISSION_PATH.parent.mkdir(
    exist_ok=True,
    parents=True)


# HELPER & DIAGNOSTIC FUNCTIONS

def summary_data(df: pd.DataFrame, df_name: str) -> pd.DataFrame:
    """Generates a comprehensive diagnostic summary of a DataFrame.
    
    Optimized for credit risk fields by explicitly tracking missing data, 
    data types, and zero counts safely across all columns.
    """
    rows, cols = df.shape
    print(f"DATA SUMMARY: {df_name.upper()}")
    print(f"Shape : {rows:,} rows × {cols} columns\n")

    # 1. Vectorized computations
    missing_counts = df.isnull().sum()
    non_null_counts = df.notnull().sum()
    unique_counts = df.nunique()
    
    # 2. Optimized vectorized check for exact zeros
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    zero_counts = pd.Series(0, index=df.columns)
    if not numeric_cols.empty:
        zero_counts[numeric_cols] = (df[numeric_cols] == 0).sum()

    # 3. Assemble structural metadata summary table
    summary = pd.DataFrame({
        "column": df.columns,
        "dtype": df.dtypes.values,
        "non_null_count": non_null_counts.values,
        "missing_count": missing_counts.values,
        "missing_percent": np.round((missing_counts.values / rows) * 100, 2),
        "zero_count": zero_counts.values,
        "unique_count": unique_counts.values
    }).reset_index(drop=True)

    return summary


def screen_outliers_iqr(df: pd.DataFrame, column: str, df_name: str) -> None:
    """Profiles the distribution and extreme anomalies of a given column using IQR.
    
    Filters out exact zeros to isolate real financial distributions.
    """
    # Isolate strictly active balances/amounts
    active_series = df[df[column] > 0][column]
    
    if active_series.empty:
        print(f"OUTLIER PROFILE: {df_name.upper()} | Column: {column}")
        print("No active positive values found for outlier screening.\n")
        return

    q25 = active_series.quantile(0.25)
    q75 = active_series.quantile(0.75)
    iqr = q75 - q25
    
    # 3.0 IQR for extreme level outliers
    upper_fence_extreme = q75 + (3.0 * iqr)
    
    extreme_count = (active_series > upper_fence_extreme).sum()
    extreme_pct = (extreme_count / len(df)) * 100
    
    print(f"OUTLIER PROFILE: {df_name.upper()} | Column: {column}")
    print(f"Max Value observed:                      {active_series.max():,}")
    print(f"95th Percentile:                         {active_series.quantile(0.95):,}")
    print(f"99th Percentile:                         {active_series.quantile(0.99):,}")
    print(f"Extreme Outlier Threshold (Q75 + 3*IQR): {upper_fence_extreme:,}")
    print(f"Number of Extreme Outliers:              {extreme_count:,} ({extreme_pct:.3f}% of total table rows)\n")


# FEATURE ENGINEERING PIPELINE

def run_feature_engineering(
    train_df: pd.DataFrame, 
    accounts_df: pd.DataFrame, 
    enquiry_df: pd.DataFrame) -> pd.DataFrame:
    """Transforms raw bureau files into structured aggregates for ML modeling.
    
    Args:
        train_df: Main target labels dataset containing primary 'uid'.
        accounts_df: Historical credit accounts and tradeline performance data.
        enquiry_df: Historical credit hard/soft inquiry attempts.
        
    Returns:
        master_df: Train dataset merged seamlessly with engineered aggregations.
    """

    print("Starting Feature Engineering Pipeline...")
    
    # COPY DATA

    train_df = train_df.copy()
    accounts_df = accounts_df.copy()
    enquiry_df = enquiry_df.copy()

    # 1. PREPROCESSING & DATA CLEANING

    for df in [train_df, accounts_df, enquiry_df]:
        df['uid'] = df['uid'].astype(str).str.strip()

    # Date Parsing
    accounts_df['open_date'] = pd.to_datetime(accounts_df['open_date'])
    accounts_df['closed_date'] = pd.to_datetime(accounts_df['closed_date'])
    enquiry_df['enquiry_date'] = pd.to_datetime(enquiry_df['enquiry_date'])

    # Loan Age
    anchor_date = pd.to_datetime('2026-01-01')

    accounts_df['loan_age_days'] = (
        anchor_date - accounts_df['open_date']).dt.days

    # Missing Value Handling
    median_age = accounts_df['loan_age_days'].median()

    accounts_df['loan_age_days'] = (
        accounts_df['loan_age_days'].fillna(median_age))

    accounts_df['loan_amount'] = (
        accounts_df['loan_amount'].fillna(
            accounts_df['loan_amount'].median()))

    # Active Loan Flag
    accounts_df['is_active'] = (
        accounts_df['closed_date'].isna().astype(int))

    # 2. CATEGORICAL ENCODING

    accounts_encoded = pd.get_dummies(
        accounts_df,
        columns=['credit_type'],
        prefix='type_acc')

    acc_cat_cols = [
        col for col in accounts_encoded.columns
        if col.startswith('type_acc_')]

    enquiry_encoded = pd.get_dummies(
        enquiry_df,
        columns=['enquiry_type'],
        prefix='type_enq')

    enq_cat_cols = [
        col for col in enquiry_encoded.columns
        if col.startswith('type_enq_')
    ]

    # 3. AGGREGATION

    print("Aggregating historical credit bureau files...")

    # Accounts Numerical Aggregation

    acc_num_aggregation = {
        'is_active': ['count', 'sum'],
        'loan_amount': ['sum', 'mean', 'max'],
        'amount_overdue': ['sum', 'max', 'mean'],
        'loan_age_days': ['max', 'min', 'mean']}

    agg_accounts_num = (
        accounts_encoded
        .groupby('uid')
        .agg(acc_num_aggregation))

    agg_accounts_num.columns = [
        f"acc_{col[0]}_{col[1]}"
        for col in agg_accounts_num.columns]

    agg_accounts_num = agg_accounts_num.reset_index()

    # Accounts Categorical Aggregation

    agg_accounts_cat = (
        accounts_encoded
        .groupby('uid')[acc_cat_cols]
        .sum()
        .reset_index())

    # Enquiry Numerical Aggregation

    enq_num_aggregation = {
        'enquiry_amt': ['count', 'sum', 'mean']}

    agg_enquiry_num = (
        enquiry_encoded
        .groupby('uid')
        .agg(enq_num_aggregation))

    agg_enquiry_num.columns = [
        f"enq_{col[0]}_{col[1]}"
        for col in agg_enquiry_num.columns]

    agg_enquiry_num = agg_enquiry_num.reset_index()

    # Enquiry Categorical Aggregation

    agg_enquiry_cat = (
        enquiry_encoded
        .groupby('uid')[enq_cat_cols]
        .sum()
        .reset_index()
    )

    # 4. MERGE FEATURE BLOCKS

    final_accounts_features = pd.merge(
        agg_accounts_num,
        agg_accounts_cat,
        on='uid',
        how='inner')

    final_enquiry_features = pd.merge(
        agg_enquiry_num,
        agg_enquiry_cat,
        on='uid',
        how='inner')

    # Combine temporary features
    feature_df = pd.merge(
        final_accounts_features,
        final_enquiry_features,
        on='uid',
        how='left')

    # 5. FEATURE ENGINEERING

    print("Creating behavioral interaction features...")

    # BASIC INTERACTION FEATURES
    
    # Measures overdue amount relative to total borrowed amount
    feature_df["overdue_ratio"] = (
        feature_df["acc_amount_overdue_sum"] /
        (feature_df["acc_loan_amount_sum"] + 1))

    # Captures spread between oldest and newest loans
    feature_df["loan_age_range"] = (
        feature_df["acc_loan_age_days_max"] -
        feature_df["acc_loan_age_days_min"])

    # Average overdue burden per active loan/account
    feature_df["avg_overdue_per_loan"] = (
        feature_df["acc_amount_overdue_sum"] /
        (feature_df["acc_is_active_sum"] + 1))

    # Average loan exposure per active account
    feature_df["loan_amount_per_active_account"] = (
        feature_df["acc_loan_amount_sum"] /
        (feature_df["acc_is_active_sum"] + 1))

    # Indicates consistency of loan history
    feature_df["loan_age_stability"] = (
        feature_df["acc_loan_age_days_mean"] /
        (feature_df["loan_age_range"] + 1))

    # ADVANCED VARIABILITY FEATURES

    # Compares oldest loan age against average loan age
    feature_df["loan_age_max_mean_ratio"] = (
        feature_df["acc_loan_age_days_max"] /
        (feature_df["acc_loan_age_days_mean"] + 1))

    # Compares newest loan age against average loan age
    feature_df["loan_age_min_mean_ratio"] = (
        feature_df["acc_loan_age_days_min"] /
        (feature_df["acc_loan_age_days_mean"] + 1))

    # Overdue amount by active accounts
    feature_df["overdue_per_active_account"] = (
        feature_df["acc_amount_overdue_sum"] /
        (feature_df["acc_is_active_sum"] + 1))

    # Loan amount by average loan age
    feature_df["loan_amount_per_loan_age"] = (
        feature_df["acc_loan_amount_sum"] /
        (feature_df["acc_loan_age_days_mean"] + 1))

    # Relationship between enquiry amount and overdue
    feature_df["enquiry_overdue_ratio"] = (
        feature_df["enq_enquiry_amt_mean"] /
        (feature_df["acc_amount_overdue_sum"] + 1))

    # Relationship between enquiry amount and active accounts
    feature_df["enquiry_active_ratio"] = (
        feature_df["enq_enquiry_amt_mean"] /
        (feature_df["acc_is_active_sum"] + 1))

    # LOG TRANSFORM FEATURES
    
    # Columns with highly skewed distributions
    log_cols = [
        "acc_loan_amount_sum",
        "acc_amount_overdue_sum",
        "enq_enquiry_amt_mean",
        "acc_amount_overdue_max",
        "acc_loan_age_days_mean"]

    for col in log_cols:

        if col in feature_df.columns:

            feature_df[f"log_{col}"] = np.log1p(
                feature_df[col])

    # 6. MASTER INTEGRATION

    print("Merging generated profiles back into main structure...")

    master_df = pd.merge(
        train_df,
        feature_df,
        on='uid',
        how='left')

    # Fill NaNs
    engineered_cols = [
        c for c in master_df.columns
        if c not in train_df.columns]

    master_df[engineered_cols] = (
        master_df[engineered_cols]
        .fillna(0))

    print(
        f"Pipeline complete. "
        f"Engineered Matrix Shape: {master_df.shape}")

    return master_df

