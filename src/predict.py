"""
Score new books with the saved model.

Usage:
    python -m src.predict                                  # scores data/raw/new_books.csv
    python -m src.predict --input my_books.csv --output predictions.csv

The input CSV needs the same raw columns as the training data (the
`popularity` column is not required). The same type-correction used during
training is applied automatically before predicting.
"""

import argparse
from pathlib import Path

import joblib
import pandas as pd

from src import config
from src.data_cleaning import fix_dtypes, load_raw_data


def load_model(path: Path = config.MODEL_PATH):
    if not Path(path).exists():
        raise FileNotFoundError(f"No trained model at {path}. Run `python main.py` first.")
    return joblib.load(path)


def predict_popularity(raw_books: pd.DataFrame, model=None) -> pd.DataFrame:
    """Return the input books with a predicted label plus a score for ranking.

    `popular_probability` is added for probabilistic models (e.g. logistic
    regression); margin-based models (e.g. LinearSVC) get `popularity_score`
    instead, where higher means more likely to be popular.
    """
    model = model or load_model()
    clean = fix_dtypes(raw_books)
    features = clean.drop(columns=[config.TARGET_COL], errors="ignore")

    result = raw_books.copy()
    predictions = model.predict(features)
    result["predicted_popularity"] = [config.POSITIVE_LABEL if p == 1 else config.NEGATIVE_LABEL
                                      for p in predictions]
    if hasattr(model, "predict_proba"):
        result["popular_probability"] = model.predict_proba(features)[:, 1].round(3)
    elif hasattr(model, "decision_function"):
        result["popularity_score"] = model.decision_function(features).round(3)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict popularity for new books.")
    parser.add_argument("--input", type=Path, default=config.NEW_BOOKS_PATH)
    parser.add_argument("--output", type=Path, default=config.REPORTS_DIR / "new_book_predictions.csv")
    args = parser.parse_args()

    predictions = predict_popularity(load_raw_data(args.input))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output, index=False)

    score_cols = [c for c in ("popular_probability", "popularity_score") if c in predictions.columns]
    preview = predictions[[config.TITLE_COL, "predicted_popularity", *score_cols]]
    if score_cols:
        preview = preview.sort_values(score_cols[0], ascending=False)   # likely bestsellers first
    print(preview.head(15).to_string(index=False))
    print(f"\nSaved {len(predictions)} predictions to {args.output}")


if __name__ == "__main__":
    main()
