"""
Prediction service used by the web app.

Wraps the saved pipeline and adds three things a UI needs:
    * converting simple form fields into the raw catalog format
    * a catalog percentile ("ranks above 78% of books") that works for both
      probabilistic and margin-based models
    * a per-book explanation: which words / signals pushed the prediction
      toward Popular or Unpopular (linear models only)
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import config
from src.data_cleaning import (
    clean_training_data,
    fix_dtypes,
    load_raw_data,
    parse_list_string,
    split_features_target,
)
from src.predict import load_model

# Human-readable names for engineered numeric features.
FRIENDLY_NUMERIC = {
    "helpfulness_ratio": "Helpfulness ratio",
    "log_total_votes": "Number of helpfulness votes",
    "log_price": "Price",
    "review_word_count": "Review length",
    "summary_word_count": "Summary length",
    "description_word_count": "Description length",
    "title_word_count": "Title length",
    config.N_AUTHORS_COL: "Number of authors",
}
TEXT_SOURCES = {
    "review_text": "Review",
    "summary": "Summary",
    "description": "Description",
    "title": "Title",
}


class InvalidBookError(ValueError):
    """Raised when submitted form data cannot describe a valid book."""


def friendly_feature_name(name: str) -> tuple[str, str]:
    """Turn 'review_text__loved' into ('Review', 'loved') for display."""
    block, _, feature = name.partition("__")
    if block in TEXT_SOURCES:
        return TEXT_SOURCES[block], feature
    if block == "categorical":
        return "Category", feature.replace(f"{config.MAIN_CATEGORY_COL}_", "")
    if feature.startswith("missingindicator_"):
        base = feature.replace("missingindicator_", "")
        return "Signal", f"{FRIENDLY_NUMERIC.get(base, base)} data"
    return "Signal", FRIENDLY_NUMERIC.get(feature, feature)


def feature_detail(name: str, scaled_value: float) -> str:
    """Short qualifier for numeric signals, based on the standardized value.

    Numeric features are standardized, so a positive value means "above the
    catalog average". Missing-data flags are positive only when data is missing.
    """
    block, _, feature = name.partition("__")
    if block != "numeric":
        return ""
    if feature.startswith("missingindicator_"):
        return "missing" if scaled_value > 0 else "present"
    return "above average" if scaled_value > 0 else "below average"


def form_to_raw_row(form: dict) -> pd.DataFrame:
    """Convert simple form fields into a one-row DataFrame in the raw CSV schema."""

    def number(key: str, default: float = 0.0) -> float:
        value = form.get(key, default)
        if value in ("", None):
            return default
        try:
            value = float(value)
        except (TypeError, ValueError):
            raise InvalidBookError(f"'{key}' must be a number.") from None
        if value < 0:
            raise InvalidBookError(f"'{key}' cannot be negative.")
        return value

    helpful = int(number("helpful_votes"))
    total = int(number("total_votes"))
    if helpful > total:
        raise InvalidBookError("Helpful votes cannot exceed total votes.")

    price = form.get("price")
    authors = [a.strip() for a in str(form.get("authors", "")).split(",") if a.strip()]
    category = str(form.get("category", "")).strip()

    row = {
        config.TITLE_COL: form.get("title", ""),
        config.PRICE_COL: "" if price in ("", None) else str(number("price")),
        config.HELPFULNESS_COL: f"{helpful}/{total}",
        config.SUMMARY_COL: form.get("review_summary", ""),
        config.REVIEW_TEXT_COL: form.get("review_text", ""),
        config.DESCRIPTION_COL: form.get("description", ""),
        config.AUTHORS_COL: str(authors) if authors else np.nan,
        config.CATEGORIES_COL: str([category]) if category else np.nan,
    }
    return pd.DataFrame([row])


def raw_row_to_form(row: pd.Series) -> dict:
    """Inverse of form_to_raw_row, used to pre-fill the form with a catalog book."""
    clean = fix_dtypes(row.to_frame().T).iloc[0]
    authors = row.get(config.AUTHORS_COL)
    return {
        "title": clean[config.TITLE_COL] if pd.notna(clean[config.TITLE_COL]) else "",
        "category": clean[config.MAIN_CATEGORY_COL],
        "price": None if pd.isna(clean[config.PRICE_COL]) else round(float(clean[config.PRICE_COL]), 2),
        "helpful_votes": int(clean[config.HELPFUL_VOTES_COL]) if pd.notna(clean[config.HELPFUL_VOTES_COL]) else 0,
        "total_votes": int(clean[config.TOTAL_VOTES_COL]) if pd.notna(clean[config.TOTAL_VOTES_COL]) else 0,
        "authors": ", ".join(parse_list_string(authors)),
        "review_summary": clean[config.SUMMARY_COL] if pd.notna(clean[config.SUMMARY_COL]) else "",
        "review_text": clean[config.REVIEW_TEXT_COL] if pd.notna(clean[config.REVIEW_TEXT_COL]) else "",
        "description": clean[config.DESCRIPTION_COL] if pd.notna(clean[config.DESCRIPTION_COL]) else "",
    }


@dataclass
class PopularityPredictor:
    """Saved model plus a reference score distribution from the training catalog."""

    model: object
    reference_scores: np.ndarray

    @classmethod
    def load(cls) -> "PopularityPredictor":
        model = load_model()
        X, _ = split_features_target(clean_training_data(load_raw_data()))
        predictor = cls(model=model, reference_scores=np.array([]))
        predictor.reference_scores = np.sort(predictor._scores(X))
        return predictor

    @property
    def classifier(self):
        return self.model.named_steps["classifier"]

    @property
    def model_name(self) -> str:
        return type(self.classifier).__name__

    def _scores(self, X: pd.DataFrame) -> np.ndarray:
        """Probability of Popular when available, otherwise the signed margin."""
        if hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(X)[:, 1]
        return self.model.decision_function(X)

    def _explain(self, X: pd.DataFrame, top_n: int) -> dict:
        """Signed contribution (value x coefficient) of each active feature."""
        if not hasattr(self.classifier, "coef_"):
            return {"available": False, "lifting": [], "holding_back": []}

        engineered = self.model.named_steps["engineer"].transform(X)
        preprocess = self.model.named_steps["preprocess"]
        row = preprocess.transform(engineered).tocsr()[0]
        coef = self.classifier.coef_.ravel()
        names = preprocess.get_feature_names_out()

        items = []
        for idx, value in zip(row.indices, row.data):
            impact = float(value * coef[idx])
            if abs(impact) < 1e-3:
                continue
            source, label = friendly_feature_name(names[idx])
            items.append({"source": source, "label": label, "detail": feature_detail(names[idx], value),
                          "impact": round(impact, 4)})

        items.sort(key=lambda item: abs(item["impact"]), reverse=True)
        return {
            "available": True,
            "lifting": [i for i in items if i["impact"] > 0][:top_n],
            "holding_back": [i for i in items if i["impact"] < 0][:top_n],
        }

    def predict(self, form: dict, top_n: int = 8) -> dict:
        """Score one book described by form fields."""
        X = fix_dtypes(form_to_raw_row(form))
        score = float(self._scores(X)[0])
        is_popular = bool(self.model.predict(X)[0] == 1)
        percentile = float(np.searchsorted(self.reference_scores, score) / len(self.reference_scores) * 100)

        return {
            "label": config.POSITIVE_LABEL if is_popular else config.NEGATIVE_LABEL,
            "is_popular": is_popular,
            "score": round(score, 4),
            "score_type": "probability" if hasattr(self.model, "predict_proba") else "margin",
            "percentile": round(percentile, 1),
            "model": self.model_name,
            "explanation": self._explain(X, top_n),
        }
