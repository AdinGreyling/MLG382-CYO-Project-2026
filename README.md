# MLG 382 — Customer churn prediction

Telecom customer churn as binary classification on tabular account data (IBM Telco benchmark). Pipeline: `data/raw/` → `src/` → `models/` → Dash in `app/` → Render.

## Dataset

- Kaggle: [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- Mirror CSV: `https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv`

Default filename: `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`  
Other files in `data/raw/` are picked up if the name contains `churn`, `telco`, or `wa_fn`, or if it is the only `.csv` there.

## Local setup

```powershell
cd "c:\Users\ading\OneDrive\Desktop\CYO MLG 382"
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Training: stratified 5-fold CV + `RandomizedSearchCV` per model (several CPU minutes). Writes `models/` and `reports/classification/`.

```powershell
cd src
..\venv\Scripts\python.exe train_churn.py
cd ..
```

Holdout validation (prints metrics):

```powershell
.\venv\Scripts\python.exe scripts\validate_model.py
```

Slide outline (`presentations/MLG382_Churn_Outline.pptx`):

```powershell
.\venv\Scripts\python.exe scripts\build_slides.py
```

Dash:

```powershell
.\venv\Scripts\python.exe -m app.app
```

Interpreter: use `.\venv\Scripts\python.exe` when the shell `python` is not the venv.

## Documentation

- `Technical_Report_MLG382_Churn.md` — dataset, EDA, preprocessing, modeling, app, deployment, testing.

## Render

- `render.yaml` / `Procfile`: `gunicorn app.app:server --bind 0.0.0.0:$PORT`
- **Build:** `pip install -r requirements.txt` only — the service expects **`models/churn_best_pipeline.joblib`** and **`models/churn_best_metadata.json`** in the repo (`.gitignore` whitelists that `joblib`). For full Dash inputs, commit at least one churn CSV under **`data/raw/`** (same schema as training).

## Pre-submission (Word doc · GitHub · live site)

| Step | Repo / action |
|------|----------------|
| **Technical specifications (Word)** | Source material: `Technical_Report_MLG382_Churn.md`, `reports/classification/`, `models/churn_best_metadata.json`, `notebooks/01_eda_telco_churn.ipynb`. Word doc itself is out of repo. |
| **GitHub** | New repo → add remote → push. **Do not** commit `venv/`. **Do** commit: `app/`, `src/`, `requirements.txt`, `Procfile`, `render.yaml`, `runtime.txt`, `.gitignore`, `README.md`, `Technical_Report_MLG382_Churn.md`, `notebooks/`, `scripts/`, `presentations/MLG382_Churn_Outline.pptx`, `reports/classification/*`, `models/churn_best_pipeline.joblib`, `models/churn_best_metadata.json`, `data/raw/*.csv` (for the app form). |
| **Render** | New Web Service from that GitHub repo; root directory = repo root; build = `pip install -r requirements.txt`; start = `gunicorn app.app:server --bind 0.0.0.0:$PORT`. Copy the public URL for the submission. |

After deploy: open the URL, run one prediction, compare behavior to local `validate_model.py` output.

## Layout

| Path | Purpose |
|------|--------|
| `data/raw/` | Raw CSV |
| `notebooks/` | EDA |
| `src/preprocess_churn.py` | Load/clean, splits, preprocessing |
| `src/train_churn.py` | CV, hyperparameter search, artifact export |
| `models/` | `joblib` pipeline + JSON metadata |
| `reports/classification/` | Metrics exports |
| `app/` | Dash + `assets/` (CSS + JS) |
| `Technical_Report_MLG382_Churn.md` | Written report |
| `scripts/validate_model.py` | Holdout metric check |
| `scripts/build_slides.py` | Generates `presentations/MLG382_Churn_Outline.pptx` |
| `presentations/MLG382_Churn_Outline.pptx` | Slide deck outline |
