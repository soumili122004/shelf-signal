"""Tests for feature engineering and an end-to-end smoke test of the pipeline."""

import numpy as np

from src import config
from src.data_cleaning import clean_training_data, split_features_target
from src.data_generation import generate_books
from src.features import BookFeatureEngineer
from src.model import build_pipeline, summarize_search, tune_model


def _small_dataset(n: int = 300):
    return split_features_target(clean_training_data(generate_books(n_samples=n)))


def test_feature_engineer_creates_numeric_features():
    X, _ = _small_dataset(50)
    features = BookFeatureEngineer().transform(X)
    for col in config.NUMERIC_FEATURES:
        assert col in features.columns
    # Ratio is either missing (no votes) or a valid fraction.
    ratio = features["helpfulness_ratio"].dropna()
    assert ((ratio >= 0) & (ratio <= 1)).all()
    # Text columns are plain strings, ready for TF-IDF.
    for col in config.TEXT_FEATURES:
        assert features[col].map(type).eq(str).all()


def test_helpfulness_ratio_is_nan_without_votes():
    X, _ = _small_dataset(200)
    features = BookFeatureEngineer().transform(X)
    no_votes = features[config.TOTAL_VOTES_COL] == 0
    assert features.loc[no_votes, "helpfulness_ratio"].isna().all()


def test_pipeline_fits_and_beats_chance():
    X, y = _small_dataset(400)
    model = build_pipeline().fit(X, y)
    assert model.score(X, y) > 0.6
    proba = model.predict_proba(X)[:, 1]
    assert np.all((proba >= 0) & (proba <= 1))


def test_quick_grid_search_runs():
    X, y = _small_dataset(300)
    search = tune_model(X, y, quick=True, n_jobs=1)
    summary = summarize_search(search)
    assert summary.loc[0, "model"] == "LogisticRegression"
    assert 0 <= summary.loc[0, "cv_accuracy"] <= 1
