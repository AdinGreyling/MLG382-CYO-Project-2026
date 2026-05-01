"""Build PowerPoint outline for MLG382 churn project."""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation


def add_title_slide(prs: Presentation, title: str, subtitle: str) -> None:
    layout = prs.slide_layouts[0]
    slide = prs.slides.add_slide(layout)
    slide.shapes.title.text = title
    sub = slide.placeholders[1]
    sub.text = subtitle


def add_bullets(prs: Presentation, title: str, bullets: list[str]) -> None:
    layout = prs.slide_layouts[1]
    slide = prs.slides.add_slide(layout)
    slide.shapes.title.text = title
    tf = slide.placeholders[1].text_frame
    if not bullets:
        return
    tf.text = bullets[0]
    for line in bullets[1:]:
        p = tf.add_paragraph()
        p.text = line
        p.level = 0


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out = root / "presentations" / "MLG382_Churn_Outline.pptx"
    out.parent.mkdir(parents=True, exist_ok=True)

    prs = Presentation()
    add_title_slide(
        prs,
        "Customer churn prediction",
        "Telco tabular data — MLG 382",
    )
    add_bullets(
        prs,
        "Dataset",
        [
            "IBM Telco-style churn CSV (binary Churn: Yes / No)",
            "Preprocessing: TotalCharges numeric coercion, customerID removed",
            "EDA: class balance, numeric/categorical churn rates, correlation",
        ],
    )
    add_bullets(
        prs,
        "Modeling",
        [
            "StratifiedKFold (k=5) + RandomizedSearchCV per algorithm",
            "Candidates: DecisionTree, RandomForest, XGBoost",
            "Holdout metrics + confusion matrices in reports/classification/",
        ],
    )
    add_bullets(
        prs,
        "Application",
        [
            "Dash UI: feature inputs, churn estimate, class probabilities",
            "Static assets: custom.css, custom.js (scroll to results on update)",
        ],
    )
    add_bullets(
        prs,
        "Deployment & validation",
        [
            "Render: gunicorn app.app:server, requirements.txt build",
            "scripts/validate_model.py — holdout accuracy / F1 / classification_report",
        ],
    )
    add_bullets(
        prs,
        "Results & next steps",
        [
            "Best model + F1(Churn=Yes) stored in models/churn_best_metadata.json",
            "Figures: export from notebooks/01_eda_telco_churn.ipynb to presentations/assets/",
        ],
    )

    prs.save(out)
    print("Wrote:", out)


if __name__ == "__main__":
    main()
