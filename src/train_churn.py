"""Train churn classifiers with stratified CV hyperparameter search; save best pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from scipy.stats import randint, uniform
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score, make_scorer
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from preprocess_churn import (
    TARGET_COL,
    build_classification_pipeline,
    load_data,
    make_train_test_split,
    split_features_target,
)

RANDOM_STATE = 42
CV_FOLDS = 5
N_ITER_SEARCH = 14


def get_dataset_path() -> Path:
    root = Path(__file__).resolve().parents[1]
    raw = root / "data" / "raw"
    preferred = raw / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    if preferred.exists():
        return preferred
    for path in sorted(raw.glob("*.csv")):
        name = path.name.lower()
        if "churn" in name or "telco" in name or "wa_fn" in name:
            return path
    csvs = list(raw.glob("*.csv"))
    if csvs:
        return csvs[0]
    raise FileNotFoundError(
        "No CSV in data/raw/. Expected Telco churn file (e.g. WA_Fn-UseC_-Telco-Customer-Churn.csv)."
    )


def ensure_output_dirs(root: Path) -> tuple[Path, Path]:
    model_dir = root / "models"
    report_dir = root / "reports" / "classification"
    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    return model_dir, report_dir


def _f1_churn_yes(y_true, y_pred) -> float:
    return float(
        f1_score(y_true, y_pred, average="binary", pos_label="Yes", zero_division=0)
    )


def train_and_evaluate() -> None:
    root = Path(__file__).resolve().parents[1]
    csv_path = get_dataset_path()
    model_dir, report_dir = ensure_output_dirs(root)

    print(f"Loading data from: {csv_path}")
    df = load_data(csv_path)
    X, y = split_features_target(df, target_col=TARGET_COL, drop_cols=[])
    X_train, X_test, y_train, y_test = make_train_test_split(X, y)

    label_encoder = LabelEncoder()
    y_train_enc = label_encoder.fit_transform(y_train)
    y_test_enc = label_encoder.transform(y_test)

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    f1_yes = make_scorer(_f1_churn_yes)

    yes_enc = int(list(label_encoder.classes_).index("Yes"))
    f1_enc = make_scorer(f1_score, average="binary", pos_label=yes_enc, zero_division=0)

    tuned: dict[str, object] = {}
    tuning_meta: dict[str, object] = {}

    # --- Decision tree ---
    print("\nRandomizedSearchCV: DecisionTree")
    dt_pipe = build_classification_pipeline(
        DecisionTreeClassifier(random_state=RANDOM_STATE, class_weight="balanced"),
        X_train,
    )
    dt_dist = {
        "model__max_depth": randint(4, 22),
        "model__min_samples_leaf": randint(1, 25),
        "model__min_samples_split": randint(2, 30),
    }
    dt_search = RandomizedSearchCV(
        dt_pipe,
        dt_dist,
        n_iter=N_ITER_SEARCH,
        cv=cv,
        scoring=f1_yes,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        refit=True,
        verbose=0,
    )
    dt_search.fit(X_train, y_train)
    tuned["DecisionTree"] = dt_search.best_estimator_
    tuning_meta["DecisionTree"] = {
        "best_params": dt_search.best_params_,
        "best_cv_f1_churn_yes": round(float(dt_search.best_score_), 4),
    }
    pd.DataFrame(dt_search.cv_results_).to_csv(
        report_dir / "decisiontree_cv_results.csv", index=False
    )

    # --- Random forest ---
    print("\nRandomizedSearchCV: RandomForest")
    rf_pipe = build_classification_pipeline(
        RandomForestClassifier(
            random_state=RANDOM_STATE,
            class_weight="balanced",
            n_jobs=1,
        ),
        X_train,
    )
    rf_dist = {
        "model__n_estimators": randint(120, 450),
        "model__max_depth": [None, 8, 12, 16, 20, 24],
        "model__min_samples_leaf": randint(1, 8),
        "model__max_features": ["sqrt", "log2", None],
    }
    rf_search = RandomizedSearchCV(
        rf_pipe,
        rf_dist,
        n_iter=N_ITER_SEARCH,
        cv=cv,
        scoring=f1_yes,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        refit=True,
        verbose=0,
    )
    rf_search.fit(X_train, y_train)
    tuned["RandomForest"] = rf_search.best_estimator_
    tuning_meta["RandomForest"] = {
        "best_params": rf_search.best_params_,
        "best_cv_f1_churn_yes": round(float(rf_search.best_score_), 4),
    }
    pd.DataFrame(rf_search.cv_results_).to_csv(
        report_dir / "randomforest_cv_results.csv", index=False
    )

    # --- XGBoost (encoded target) ---
    print("\nRandomizedSearchCV: XGBoost")
    xgb_pipe = build_classification_pipeline(
        XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),
        X_train,
    )
    xgb_dist = {
        "model__n_estimators": randint(150, 450),
        "model__max_depth": randint(3, 9),
        "model__learning_rate": uniform(0.03, 0.12),
        "model__subsample": uniform(0.75, 0.2),
        "model__colsample_bytree": uniform(0.75, 0.2),
    }
    xgb_search = RandomizedSearchCV(
        xgb_pipe,
        xgb_dist,
        n_iter=N_ITER_SEARCH,
        cv=cv,
        scoring=f1_enc,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        refit=True,
        verbose=0,
    )
    xgb_search.fit(X_train, y_train_enc)
    tuned["XGBoost"] = xgb_search.best_estimator_
    tuning_meta["XGBoost"] = {
        "best_params": xgb_search.best_params_,
        "best_cv_f1_churn_yes_encoded_target": round(float(xgb_search.best_score_), 4),
    }
    pd.DataFrame(xgb_search.cv_results_).to_csv(
        report_dir / "xgboost_cv_results.csv", index=False
    )

    summary_rows: list[dict[str, float | str]] = []
    best_name = ""
    best_pipeline = None
    best_f1 = -1.0

    for name, pipeline in tuned.items():
        if name == "XGBoost":
            y_pred_enc = pipeline.predict(X_test)
            y_pred = pd.Series(
                label_encoder.inverse_transform(y_pred_enc),
                index=y_test.index,
            )
            y_test_for_metrics = y_test
        else:
            y_pred = pipeline.predict(X_test)
            y_test_for_metrics = y_test

        f1_positive = f1_score(
            y_test_for_metrics,
            y_pred,
            average="binary",
            pos_label="Yes",
            zero_division=0,
        )
        macro_f1 = f1_score(y_test_for_metrics, y_pred, average="macro", zero_division=0)

        summary_rows.append(
            {
                "model": name,
                "f1_churn_positive_holdout": round(float(f1_positive), 4),
                "macro_f1_holdout": round(float(macro_f1), 4),
            }
        )

        class_report = classification_report(
            y_test_for_metrics, y_pred, output_dict=True, zero_division=0
        )
        (report_dir / f"{name.lower()}_classification_report.json").write_text(
            json.dumps(class_report, indent=2),
            encoding="utf-8",
        )

        labels = sorted(y_test_for_metrics.unique(), key=lambda x: str(x))
        cm = confusion_matrix(y_test_for_metrics, y_pred, labels=labels)
        pd.DataFrame(cm, index=labels, columns=labels).to_csv(
            report_dir / f"{name.lower()}_confusion_matrix.csv",
            index=True,
        )

        print(f"{name} holdout f1(churn=Yes)={f1_positive:.4f} macro_f1={macro_f1:.4f}")

        if f1_positive > best_f1:
            best_f1 = f1_positive
            best_name = name
            best_pipeline = pipeline

    pd.DataFrame(summary_rows).sort_values(
        by="f1_churn_positive_holdout", ascending=False
    ).to_csv(report_dir / "model_comparison.csv", index=False)

    (report_dir / "tuning_summary.json").write_text(
        json.dumps(
            {
                "cv": "StratifiedKFold",
                "n_splits": CV_FOLDS,
                "search": "RandomizedSearchCV",
                "n_iter": N_ITER_SEARCH,
                "models": tuning_meta,
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    if best_pipeline is None:
        raise RuntimeError("Training finished without a best model.")

    best_model_path = model_dir / "churn_best_pipeline.joblib"
    joblib.dump(best_pipeline, best_model_path)

    metadata = {
        "best_model": best_name,
        "best_f1_churn_positive_holdout": round(float(best_f1), 4),
        "target_column": TARGET_COL,
        "dataset_path": str(csv_path),
        "class_labels": [str(c) for c in label_encoder.classes_],
        "best_model_uses_label_encoding": best_name == "XGBoost",
        "positive_class_label": "Yes",
        "hyperparameter_search": {
            "cv_folds": CV_FOLDS,
            "randomized_search_iterations": N_ITER_SEARCH,
        },
    }
    (model_dir / "churn_best_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print("\nTraining complete.")
    print(f"Best model: {best_name} (holdout f1 churn=Yes={best_f1:.4f})")
    print(f"Saved model: {best_model_path}")


if __name__ == "__main__":
    train_and_evaluate()
