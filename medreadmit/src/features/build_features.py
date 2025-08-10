import os
from typing import Tuple, List
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from ..utils.paths import RAW_DIR, PROCESSED_DIR
from ..data.schema import UciDiabetesSchema


def load_raw_dataframe() -> pd.DataFrame:
    path = os.path.join(RAW_DIR, "diabetic_data.csv")
    if not os.path.exists(path):
        raise FileNotFoundError("Raw CSV not found. Run downloader first.")
    df = pd.read_csv(path)
    return df


def clean_label(df: pd.DataFrame) -> pd.DataFrame:
    # Convert readmitted into binary {1: <30, 0: other}
    df = df.copy()
    df[UciDiabetesSchema.target_column()] = (
        (df[UciDiabetesSchema.target_column()] == UciDiabetesSchema.positive_class()).astype(int)
    )
    return df


def basic_filtering(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Remove rows with missing gender or unknown gender
    df = df[df["gender"].isin(["Male", "Female"])]
    # Remove records marked as died (discharge disposition id 11, 19, 20, 21)
    df = df[~df["discharge_disposition_id"].isin([11, 19, 20, 21])]
    return df


def train_val_test_split(df: pd.DataFrame, test_size: float = 0.2, val_size: float = 0.1, random_state: int = 42):
    X = df.drop(columns=[UciDiabetesSchema.target_column()])
    y = df[UciDiabetesSchema.target_column()].values
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    val_rel = val_size / (1 - test_size)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=1 - val_rel, random_state=random_state, stratify=y_temp
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def build_preprocess_pipeline(X: pd.DataFrame) -> Tuple[Pipeline, List[str]]:
    categorical_cols = [
        col for col in X.columns
        if X[col].dtype == object or str(X[col].dtype).startswith("category")
    ]
    numeric_cols = [col for col in X.columns if col not in categorical_cols]

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )

    pipeline = Pipeline(steps=[("preprocessor", preprocessor)])
    return pipeline, categorical_cols + numeric_cols


def fit_transform_save():
    df = load_raw_dataframe()
    df = clean_label(df)
    df = basic_filtering(df)
    X_train, X_val, X_test, y_train, y_val, y_test = train_val_test_split(df)

    preprocess, col_order = build_preprocess_pipeline(X_train)
    X_train_t = preprocess.fit_transform(X_train)
    X_val_t = preprocess.transform(X_val)
    X_test_t = preprocess.transform(X_test)

    np.save(os.path.join(PROCESSED_DIR, "X_train.npy"), X_train_t)
    np.save(os.path.join(PROCESSED_DIR, "X_val.npy"), X_val_t)
    np.save(os.path.join(PROCESSED_DIR, "X_test.npy"), X_test_t)
    np.save(os.path.join(PROCESSED_DIR, "y_train.npy"), y_train)
    np.save(os.path.join(PROCESSED_DIR, "y_val.npy"), y_val)
    np.save(os.path.join(PROCESSED_DIR, "y_test.npy"), y_test)

    # save fitted preprocessor
    import joblib

    joblib.dump(preprocess, os.path.join(PROCESSED_DIR, "preprocess.joblib"))

    return {
        "shapes": {
            "X_train": X_train_t.shape,
            "X_val": X_val_t.shape,
            "X_test": X_test_t.shape,
        }
    }