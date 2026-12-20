"""
Feature engineering.

Two building blocks, both sklearn-compatible so they live inside one pipeline:

1. BookFeatureEngineer
   A stateless transformer that derives new numeric columns from the cleaned
   data (helpfulness ratio, log-scaled counts, text lengths, ...).

2. build_preprocessor()
   A ColumnTransformer that turns every feature family into numbers:
     * numeric      -> median imputation (+ missing flags) -> standard scaling
     * categorical  -> one-hot encoding (rare categories grouped together)
     * text         -> one TF-IDF vectorizer per text column

Because these steps are inside the pipeline, they are fitted on training folds
only, which prevents data leakage during cross-validation.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config


def _word_count(series: pd.Series) -> pd.Series:
    """Number of words in each text cell (0 for missing)."""
    return series.fillna("").astype(str).str.split().str.len().astype(float)


class BookFeatureEngineer(BaseEstimator, TransformerMixin):
    """Create model-ready numeric features from the cleaned book columns.

    Stateless: `fit` learns nothing, so it is safe to apply to any data split.
    """

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()

        # Helpfulness ratio = helpful / total. Undefined (NaN) when nobody voted;
        # the imputer later fills it and adds a "was missing" indicator.
        total = X[config.TOTAL_VOTES_COL]
        X["helpfulness_ratio"] = np.where(total > 0, X[config.HELPFUL_VOTES_COL] / total.replace(0, np.nan), np.nan)

        # Counts and prices are right-skewed; log1p compresses large values.
        X["log_total_votes"] = np.log1p(total)
        X["log_price"] = np.log1p(X[config.PRICE_COL])

        # Text length features: longer reviews/descriptions can signal engagement.
        # A missing description simply has a word count of 0, so no separate flag is needed.
        X["review_word_count"] = _word_count(X[config.REVIEW_TEXT_COL])
        X["summary_word_count"] = _word_count(X[config.SUMMARY_COL])
        X["description_word_count"] = _word_count(X[config.DESCRIPTION_COL])
        X["title_word_count"] = _word_count(X[config.TITLE_COL])

        # TF-IDF needs plain strings, not missing values.
        for col in config.TEXT_FEATURES:
            X[col] = X[col].fillna("").astype(str)

        return X


def make_text_vectorizer(max_features: int | None = None) -> TfidfVectorizer:
    """TF-IDF settings shared by all text columns."""
    return TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),     # single words and two-word phrases ("not worth")
        min_df=2,               # ignore terms seen in only one document
        sublinear_tf=True,      # dampen the effect of repeated words
        max_features=max_features,
    )


def build_preprocessor() -> ColumnTransformer:
    """Map every feature family to a numeric matrix (sparse, stacked side by side)."""
    numeric_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("encode", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10)),
    ])

    transformers = [
        ("numeric", numeric_pipeline, config.NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, config.CATEGORICAL_FEATURES),
        # A single column name (not a list) passes a 1-D series, which TF-IDF expects.
        ("review_text", make_text_vectorizer(), config.REVIEW_TEXT_COL),
        ("summary", make_text_vectorizer(), config.SUMMARY_COL),
        ("description", make_text_vectorizer(), config.DESCRIPTION_COL),
        ("title", make_text_vectorizer(), config.TITLE_COL),
    ]
    # Any column not listed above (raw strings, ids, ...) is dropped.
    return ColumnTransformer(transformers, remainder="drop", sparse_threshold=1.0)
