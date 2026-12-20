"""
Dashboard data for the web app.

Collects everything the "Explore" and "Model" sections display into one
JSON-friendly dict: dataset overview, per-category statistics, helpfulness
histograms, the vote-count trend, and the saved training reports.
"""

import json

import numpy as np
import pandas as pd

from src import config
from src.data_cleaning import clean_training_data, load_raw_data
from src.features import BookFeatureEngineer
from webapp.predictor import friendly_feature_name

HELPFULNESS_BINS = np.linspace(0, 1, 11)       # ten 0.1-wide buckets
MAX_VOTE_BUCKET = 8                            # 8 or more votes are grouped together


def _share_popular(series: pd.Series) -> float:
    return round(float((series == config.POSITIVE_LABEL).mean()), 4)


def _helpfulness_histogram(frame: pd.DataFrame) -> dict:
    """Counts per helpfulness bucket, split by popularity."""
    labels = [f"{lo:.1f}–{hi:.1f}" for lo, hi in zip(HELPFULNESS_BINS[:-1], HELPFULNESS_BINS[1:])]
    result = {"bins": labels}
    for key, label in (("popular", config.POSITIVE_LABEL), ("unpopular", config.NEGATIVE_LABEL)):
        values = frame.loc[frame[config.TARGET_COL] == label, "helpfulness_ratio"].dropna()
        counts, _ = np.histogram(values, bins=HELPFULNESS_BINS)
        result[key] = counts.tolist()
    result["no_votes"] = int(frame["helpfulness_ratio"].isna().sum())
    return result


def _group_stats(name: str, group: pd.DataFrame) -> dict:
    """Summary numbers for one group of books (a category, or the whole catalog)."""
    def median_or_none(col: str, digits: int):
        values = group[col].dropna()
        return round(float(values.median()), digits) if len(values) else None

    return {
        "name": name,
        "count": int(len(group)),
        "popular_rate": _share_popular(group[config.TARGET_COL]),
        "median_price": median_or_none(config.PRICE_COL, 2),
        "avg_votes": round(float(group[config.TOTAL_VOTES_COL].mean()), 2),
    }


def _category_stats(frame: pd.DataFrame) -> list[dict]:
    rows = [_group_stats(name, group) for name, group in frame.groupby(config.MAIN_CATEGORY_COL)]
    return sorted(rows, key=lambda r: -r["count"])


def _votes_trend(frame: pd.DataFrame) -> dict:
    """Share of popular books for each number of helpfulness votes."""
    buckets = frame[config.TOTAL_VOTES_COL].clip(upper=MAX_VOTE_BUCKET).astype(int)
    grouped = frame.groupby(buckets)[config.TARGET_COL]
    labels = [str(v) if v < MAX_VOTE_BUCKET else f"{MAX_VOTE_BUCKET}+" for v in grouped.groups]
    return {
        "labels": labels,
        "popular_rate": [_share_popular(s) for _, s in grouped],
        "count": [int(len(s)) for _, s in grouped],
    }


def _read_reports() -> dict:
    """Load metrics, model comparison and top features written by main.py."""
    metrics_path = config.REPORTS_DIR / "metrics.json"
    comparison_path = config.REPORTS_DIR / "model_comparison.csv"
    features_path = config.REPORTS_DIR / "top_features.csv"

    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}

    comparison = []
    if comparison_path.exists():
        table = pd.read_csv(comparison_path)
        comparison = [
            {"model": r.model, "cv_accuracy": round(r.cv_accuracy, 4), "cv_std": round(r.cv_std, 4),
             "params": r.params}
            for r in table.itertuples()
        ]

    top_features = []
    if features_path.exists():
        for r in pd.read_csv(features_path).itertuples():
            source, label = friendly_feature_name(r.feature)
            top_features.append({"source": source, "label": label,
                                 "weight": round(float(r.weight), 4), "direction": r.direction})

    return {"metrics": metrics, "model_comparison": comparison, "top_features": top_features}


def build_insights() -> dict:
    """Assemble the full dashboard payload (computed once at app start-up)."""
    raw = load_raw_data()
    clean = clean_training_data(raw)
    frame = BookFeatureEngineer().transform(clean)

    histograms = {"All": _helpfulness_histogram(frame)}
    for name, group in frame.groupby(config.MAIN_CATEGORY_COL):
        histograms[name] = _helpfulness_histogram(group)

    return {
        "dataset": {
            "raw_rows": int(len(raw)),
            "clean_rows": int(len(clean)),
            "removed_rows": int(len(raw) - len(clean)),
            "popular_share": _share_popular(clean[config.TARGET_COL]),
            "n_categories": int(clean[config.MAIN_CATEGORY_COL].nunique()),
            "missing_pct": {
                "Description": round(float(clean[config.DESCRIPTION_COL].isna().mean() * 100), 1),
                "Price": round(float(clean[config.PRICE_COL].isna().mean() * 100), 1),
                "Authors": round(float(clean[config.N_AUTHORS_COL].isna().mean() * 100), 1),
                "Category": round(float((clean[config.MAIN_CATEGORY_COL] == "Unknown").mean() * 100), 1),
            },
        },
        "overall": _group_stats("All", frame),
        "categories": _category_stats(frame),
        "helpfulness": histograms,
        "votes_trend": _votes_trend(frame),
        **_read_reports(),
    }
