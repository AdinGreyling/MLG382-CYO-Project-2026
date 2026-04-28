"""Dash web app: customer churn risk prediction (Telco-style tabular data)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from dash import ALL, Dash, Input, Output, State, dcc, html

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from preprocess_churn import TARGET_COL, load_data  # noqa: E402

MODEL_PATH = ROOT / "models" / "churn_best_pipeline.joblib"
META_PATH = ROOT / "models" / "churn_best_metadata.json"


def _resolve_csv_path() -> Path | None:
    raw = ROOT / "data" / "raw"
    preferred = raw / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    if preferred.exists():
        return preferred
    for path in sorted(raw.glob("*.csv")):
        return path
    return None


def _load_model_and_reference():
    if not MODEL_PATH.exists() or not META_PATH.exists():
        return None, None, None, None
    pipeline = joblib.load(MODEL_PATH)
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    csv_path = _resolve_csv_path()
    if csv_path is None or not csv_path.exists():
        return pipeline, meta, None, None
    df_full = load_data(csv_path)
    if TARGET_COL not in df_full.columns:
        return pipeline, meta, None, None
    feature_cols = [c for c in df_full.columns if c != TARGET_COL]
    return pipeline, meta, df_full, feature_cols


pipeline, clf_meta, df_full, feature_cols = _load_model_and_reference()

if df_full is not None and feature_cols:
    _churn_rows = df_full[df_full[TARGET_COL].astype(str).str.lower() == "yes"]
    _baseline_df = _churn_rows if len(_churn_rows) > 50 else df_full
    numeric_defaults = (
        _baseline_df[feature_cols]
        .select_dtypes(include="number")
        .median(numeric_only=True)
        .to_dict()
    )
    cat_defaults: dict[str, object] = {}
    for c in _baseline_df[feature_cols].select_dtypes(exclude="number").columns:
        mode_series = _baseline_df[c].mode()
        cat_defaults[c] = mode_series.iloc[0] if not mode_series.empty else df_full[c].iloc[0]
else:
    numeric_defaults = {}
    cat_defaults = {}


def field_style():
    return {"marginBottom": "1rem"}


def label_block(title: str, hint: str) -> html.Div:
    children = [html.Span(title, className="field-title")]
    if hint:
        children.append(html.Span(f" · {hint}", className="field-hint"))
    return html.Div(children, className="field-label-row")


def build_inputs() -> list:
    if df_full is None or not feature_cols:
        return [
            html.P(
                "Churn CSV required in data/raw/; run src/train_churn.py from repo root "
                "(project venv).",
                className="muted",
            )
        ]

    children: list = []
    for col in feature_cols:
        if col in df_full.select_dtypes(include="number").columns:
            default = float(numeric_defaults.get(col, 0))
            children.append(
                html.Div(
                    [
                        label_block(col.replace("_", " "), ""),
                        dcc.Input(
                            id={"type": "feature", "field": col},
                            type="number",
                            value=default,
                            className="input-text",
                        ),
                    ],
                    style=field_style(),
                )
            )
        else:
            options = sorted(df_full[col].dropna().astype(str).unique().tolist())
            default = cat_defaults.get(col, options[0] if options else None)
            children.append(
                html.Div(
                    [
                        label_block(col.replace("_", " "), ""),
                        dcc.Dropdown(
                            id={"type": "feature", "field": col},
                            options=[{"label": o, "value": o} for o in options],
                            value=str(default) if default is not None else None,
                            clearable=False,
                            className="dropdown-compact",
                        ),
                    ],
                    style=field_style(),
                )
            )
    return children


def build_status_banner() -> html.Div | None:
    if pipeline is None:
        return html.Div(
            [
                html.Strong("Model not found. "),
                html.Span(
                    "Install requirements, place CSV in data/raw/, run src/train_churn.py "
                    "(venv interpreter)."
                ),
            ],
            className="banner banner-warn",
        )
    if df_full is None:
        return html.Div(
            [
                html.Strong("Dataset not found for form defaults. "),
                html.Span("No CSV in data/raw/; default form values unavailable."),
            ],
            className="banner banner-warn",
        )
    return None


external_stylesheets = []
app = Dash(
    __name__,
    external_stylesheets=external_stylesheets,
    suppress_callback_exceptions=True,
)
app.title = "Churn Prediction | MLG 382"

banner = build_status_banner()
app.layout = html.Div(
    className="page",
    children=[
        html.Header(
            className="header",
            children=[
                html.H1("Customer churn prediction"),
                html.P(
                    "Telco account attributes — binary Churn classification (IBM benchmark data).",
                    className="subtitle",
                ),
            ],
        ),
        html.Div(
            className="layout",
            children=[
                html.Aside(
                    className="panel panel-inputs",
                    children=[
                        html.H2("Customer profile"),
                        *( [banner] if banner else [] ),
                        html.Form(
                            id="churn-form",
                            children=[
                                *build_inputs(),
                                html.Button(
                                    "Estimate churn risk",
                                    id="predict-btn",
                                    type="button",
                                    className="btn-primary",
                                    n_clicks=0,
                                ),
                            ],
                        ),
                    ],
                ),
                html.Main(
                    className="panel panel-results",
                    children=[
                        html.H2("Model output"),
                        html.Div(id="prediction-output", className="result-card"),
                        html.Div(
                            id="model-meta",
                            className="muted small",
                            children=(
                                [
                                    html.P(f"Loaded model: {clf_meta.get('best_model', '?')}"),
                                    html.P(
                                        "Holdout F1 (churn=Yes): "
                                        f"{clf_meta.get('best_f1_churn_positive_holdout', clf_meta.get('best_f1_churn_positive', '?'))}"
                                    ),
                                ]
                                if clf_meta
                                else [html.P("Metrics load from training metadata JSON.")]
                            ),
                        ),
                    ],
                ),
            ],
        ),
    ],
)


@app.callback(
    Output("prediction-output", "children"),
    Input("predict-btn", "n_clicks"),
    State({"type": "feature", "field": ALL}, "value"),
    State({"type": "feature", "field": ALL}, "id"),
    prevent_initial_call=False,
)
def predict(n_clicks: int, values: list, ids: list):
    if pipeline is None:
        return html.P("No pipeline in models/; run src/train_churn.py.", className="muted")
    if df_full is None or not feature_cols:
        return html.P("No reference CSV in data/raw/; form inputs unavailable.", className="muted")
    if not ids:
        return html.P("No form fields; add CSV to data/raw/ and reload.", className="muted")
    if n_clicks == 0:
        return html.P('Set fields, then run "Estimate churn risk".', className="muted")

    row: dict[str, object] = {}
    for comp_id, val in zip(ids, values, strict=True):
        row[comp_id["field"]] = val

    X = pd.DataFrame([row])
    for col in feature_cols:
        if col in df_full.select_dtypes(include="number").columns:
            X[col] = pd.to_numeric(X[col], errors="coerce")

    try:
        pred = pipeline.predict(X)[0]
        proba = None
        if hasattr(pipeline, "predict_proba"):
            proba_arr = pipeline.predict_proba(X)[0]
            classes = getattr(pipeline.named_steps["model"], "classes_", None)
            if classes is not None:
                proba = dict(zip(classes.astype(str), proba_arr.round(4).tolist()))
            else:
                proba = {"negative": float(proba_arr[0]), "positive": float(proba_arr[-1])}
    except Exception as exc:  # noqa: BLE001
        return html.P(f"Prediction error: {exc}", className="error-text")

    churn_yes = str(pred).strip().lower() in {"yes", "1", "true"}
    headline = "Likely to churn" if churn_yes else "Likely to stay"
    items = [html.Li(f"Predicted class: {pred}")]
    if proba:
        items.append(html.Li(f"Estimated class probabilities: {proba}"))

    return html.Div(
        [
            html.P(headline, className="headline-result"),
            html.Ul(items),
        ]
    )


server = app.server

if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=8050)
