"""Preprocessing for Telco-style customer churn datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

TARGET_COL = "Churn"
RANDOM_STATE = 42
TEST_SIZE = 0.2
ID_COL = "customerID"


def load_data(csv_path: str | Path) -> pd.DataFrame:
    """Load CSV, coerce known messy fields, drop ID column."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")

    df = pd.read_csv(path)
    if df.empty:
        raise ValueError("Dataset is empty.")

    df.columns = [c.strip() for c in df.columns]

    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    if ID_COL in df.columns:
        df = df.drop(columns=[ID_COL])

    return df


def validate_schema(
    df: pd.DataFrame,
    target_col: str = TARGET_COL,
    required_cols: Iterable[str] | None = None,
) -> None:
    missing: list[str] = []
    if target_col not in df.columns:
        missing.append(target_col)
    if required_cols:
        for col in required_cols:
            if col not in df.columns:
                missing.append(col)
    if missing:
        raise ValueError(f"Missing columns: {sorted(set(missing))}")


def split_features_target(
    df: pd.DataFrame,
    target_col: str = TARGET_COL,
    drop_cols: Iterable[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    validate_schema(df, target_col=target_col)
    y = df[target_col].copy()
    X = df.drop(columns=[target_col]).copy()
    if drop_cols:
        to_drop = [c for c in drop_cols if c in X.columns]
        if to_drop:
            X = X.drop(columns=to_drop)
    if X.empty:
        raise ValueError("No feature columns left after dropping columns.")
    return X, y


def get_feature_types(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    categorical_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
    if not categorical_cols and not numeric_cols:
        raise ValueError("No usable feature columns found.")
    return categorical_cols, numeric_cols


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    categorical_cols, numeric_cols = get_feature_types(X)

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("cat", categorical_pipeline, categorical_cols),
            ("num", numeric_pipeline, numeric_cols),
        ],
        remainder="drop",
    )


def make_train_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
):
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


def build_classification_pipeline(model, X: pd.DataFrame) -> Pipeline:
    preprocessor = build_preprocessor(X)
    return Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", model),
        ]
    )


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    candidates = list((root / "data" / "raw").glob("*.csv"))
    if not candidates:
        print("No CSV in data/raw/. Add the Telco churn file.")
    else:
        df = load_data(candidates[0])
        X, y = split_features_target(df)
        X_train, X_test, y_train, y_test = make_train_test_split(X, y)
        print("Shape:", df.shape, "Train:", X_train.shape, "Test:", X_test.shape)
        print("Churn rate:", y.value_counts(normalize=True).round(3).to_dict())
