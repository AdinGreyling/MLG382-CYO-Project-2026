# Technical report — customer churn prediction (MLG 382)

## 1. Objective

Binary classification: predict `Churn` (Yes / No) from telecom account attributes (IBM Telco benchmark).

## 2. Data

- **Source:** `data/raw/` CSV (Telco customer churn; filenames `WA_Fn-UseC_-Telco-Customer-Churn.csv` or `Telco_customer_churn.csv`).
- **Target:** `Churn`.
- **Identifier removed:** `customerID` dropped before modeling.
- **Coercion:** `TotalCharges` parsed with `errors="coerce"`; missing values handled inside the sklearn preprocessing pipeline (median / most frequent imputation).

## 3. Exploratory analysis

- **Notebook:** `notebooks/01_eda_telco_churn.ipynb`
- **Contents:** row/column shape, dtypes, missingness after load, `Churn` frequency, numeric histograms + correlation matrix, boxplots by `Churn`, categorical churn rates, tenure vs monthly charges scatter.
- **Figures for slides:** `presentations/assets/` (PNG exports from the notebook).

## 4. Preprocessing and feature matrix

- **Module:** `src/preprocess_churn.py`
- **Steps:** numeric median imputation; categorical most-frequent imputation + one-hot encoding (`handle_unknown="ignore"`); column transformer inside a single sklearn `Pipeline` with the classifier.

## 5. Modeling

- **Training script:** `src/train_churn.py`
- **Split:** stratified train/test (`TEST_SIZE=0.2`, `RANDOM_STATE=42`).
- **Algorithms:** `DecisionTreeClassifier`, `RandomForestClassifier`, `XGBClassifier` (binary logistic objective).
- **Cross-validation:** `StratifiedKFold` with `n_splits=5`, `shuffle=True`, same random seed.
- **Hyperparameters:** `RandomizedSearchCV` per model (`n_iter=14`), scoring = F1 with positive label `Churn=Yes` (encoded target for XGBoost uses the matching positive index from `LabelEncoder`).
- **Artifacts:**
  - `models/churn_best_pipeline.joblib` — best holdout F1 (churn=Yes) among the three tuned pipelines.
  - `models/churn_best_metadata.json` — best model name, holdout F1, class labels, encoding flag.
  - `reports/classification/*_cv_results.csv` — full CV trial tables.
  - `reports/classification/tuning_summary.json` — best parameters and CV scores per model.
  - `reports/classification/model_comparison.csv` — holdout F1 / macro-F1 summary.
  - Per-model `*_classification_report.json` and `*_confusion_matrix.csv` on the holdout set.

## 6. Web application

- **Stack:** Plotly Dash (`app/app.py`), served locally via `python -m app.app` and in production via Gunicorn (`Procfile`).
- **Behavior:** dynamic inputs per training feature; prediction + `predict_proba` when available; metadata panel reads `churn_best_metadata.json`.
- **Front-end assets:** `app/assets/custom.css` (layout and theme), `app/assets/custom.js` (scrolls the results panel when prediction output updates).

## 7. Deployment

- **Platform:** Render blueprint `render.yaml` + `runtime.txt` (Python 3.11.x).
- **Start command:** `gunicorn app.app:server --bind 0.0.0.0:$PORT`.
- **Build:** `pip install -r requirements.txt`. Production requires either committed `models/churn_best_pipeline.joblib` (+ metadata) or an extended build that fetches the CSV and runs `train_churn.py` (see `.gitignore` for `*.joblib`).

## 8. Testing and validation

- **Script:** `scripts/validate_model.py` — reloads the saved pipeline, reproduces the stratified split, prints holdout accuracy, F1 (Churn=Yes), and `classification_report`.
- **Manual:** Dash smoke test on representative field combinations; compare narrative to holdout confusion exports.

## 9. Limitations and extensions

- Hyperparameter search is randomized and capped at 14 iterations per model; denser grids or larger `n_iter` may improve scores at higher compute cost.
- No calibration or threshold tuning on predicted probabilities.
- **Extensions:** SHAP or permutation importance; calibration curves; API authentication if exposed publicly.

## 10. File index

| Path | Role |
|------|------|
| `data/raw/*.csv` | Raw Telco churn table |
| `notebooks/01_eda_telco_churn.ipynb` | EDA |
| `src/preprocess_churn.py` | Cleaning + sklearn preprocessing |
| `src/train_churn.py` | CV + tuning + artifact export |
| `app/app.py` | Dash server |
| `app/assets/custom.css` | Styles |
| `app/assets/custom.js` | Client-side UX |
| `scripts/validate_model.py` | Holdout metrics check |
| `scripts/build_slides.py` | Generates `presentations/MLG382_Churn_Outline.pptx` |
| `presentations/MLG382_Churn_Outline.pptx` | Slide outline |
| `README.md` | Runbook |
