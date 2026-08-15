import os
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from imblearn.over_sampling import SMOTE

from config import (
    DATA_PATH, PROCESSED_DIR, TARGET_COLUMN,
    TEST_SIZE, RANDOM_STATE
)

def load_dataset():
    df = pd.read_csv(DATA_PATH)
    return df

def clean_dataset(df):
    df = df.copy()
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.fillna(0)

    # Drop constant columns
    nunique = df.nunique()
    constant_cols = nunique[nunique <= 1].index.tolist()
    df = df.drop(columns=constant_cols, errors="ignore")

    return df

def encode_features(df, target_col):
    df = df.copy()

    if "device" in df.columns:
        df = df.drop(columns=["device"])

    X = df.drop(columns=[target_col])
    y = df[target_col]

    X = X.apply(pd.to_numeric, errors="coerce").fillna(0)

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    return X, y_encoded, label_encoder

def split_scale_balance(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    smote = SMOTE(random_state=RANDOM_STATE)
    X_train_bal, y_train_bal = smote.fit_resample(X_train_scaled, y_train)

    return X_train_bal, X_test_scaled, y_train_bal, y_test, scaler

def save_preprocessing_artifacts(label_encoder, scaler, feature_columns):
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    joblib.dump(label_encoder, os.path.join(PROCESSED_DIR, "label_encoder.pkl"))
    joblib.dump(scaler, os.path.join(PROCESSED_DIR, "scaler.pkl"))
    joblib.dump(feature_columns, os.path.join(PROCESSED_DIR, "feature_columns.pkl"))

def run_preprocessing():
    df = load_dataset()
    df = clean_dataset(df)

    X, y, label_encoder = encode_features(df, TARGET_COLUMN)
    feature_columns = X.columns.tolist()

    X_train, X_test, y_train, y_test, scaler = split_scale_balance(X, y)
    save_preprocessing_artifacts(label_encoder, scaler, feature_columns)

    return X_train, X_test, y_train, y_test, feature_columns