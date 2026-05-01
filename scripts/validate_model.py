"""Holdout check: reload pipeline + data, same split seed, print classification metrics."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from preprocess_churn import (  # noqa: E402
    TARGET_COL,
    load_data,
    make_train_test_split,
    split_features_target,
)
from train_churn import get_dataset_path  # noqa: E402


def main() -> None:
    model_path = ROOT / "models" / "churn_best_pipeline.joblib"
    meta_path = ROOT / "models" / "churn_best_metadata.json"
    if not model_path.exists():
        raise SystemExit(f"Missing {model_path}")

    pipeline = joblib.load(model_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    uses_enc = meta.get("best_model_uses_label_encoding", False)

    from sklearn.preprocessing import LabelEncoder  # noqa: PLC0415

    le = LabelEncoder()
    csv_path = get_dataset_path()
    df = load_data(csv_path)
    X, y = split_features_target(df, target_col=TARGET_COL, drop_cols=[])
    _, X_test, _, y_test = make_train_test_split(X, y)
    y_true = y_test

    if uses_enc:
        le.fit(y)
        y_pred_enc = pipeline.predict(X_test)
        y_pred = pd.Series(le.inverse_transform(y_pred_enc), index=y_test.index)
    else:
        y_pred = pipeline.predict(X_test)

    acc = accuracy_score(y_true, y_pred)
    f1p = f1_score(y_true, y_pred, average="binary", pos_label="Yes", zero_division=0)
    print("Holdout accuracy:", round(acc, 4))
    print("Holdout F1 (Churn=Yes):", round(float(f1p), 4))
    print(classification_report(y_true, y_pred, zero_division=0))


if __name__ == "__main__":
    main()
