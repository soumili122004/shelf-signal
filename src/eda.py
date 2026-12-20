"""
Quick exploratory data analysis (EDA).

Produces a short text report plus a handful of figures that answer:
    * What do the raw types look like, and what is missing / duplicated?
    * Is the target balanced?
    * How is review helpfulness distributed within each category?
    * Which categories and numeric signals relate to popularity?

All outputs are written to outputs/figures and outputs/reports.
"""

import io

import matplotlib

matplotlib.use("Agg")  # render to files; no display needed
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src import config
from src.features import BookFeatureEngineer

sns.set_theme(style="whitegrid")


def _save(fig, name: str) -> None:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / name, dpi=120, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Text report
# ---------------------------------------------------------------------------

def describe_data(raw: pd.DataFrame, clean: pd.DataFrame) -> str:
    """Build a plain-text summary of data quality before and after cleaning."""
    buffer = io.StringIO()
    write = lambda text="": buffer.write(text + "\n")

    write("=" * 70)
    write("EDA SUMMARY")
    write("=" * 70)
    write(f"Raw shape:     {raw.shape}")
    write(f"Cleaned shape: {clean.shape}")
    write(f"Exact duplicate rows in raw data: {raw.duplicated().sum()}")
    write(f"Rows with a missing label in raw data: {raw[config.TARGET_COL].isna().sum()}")
    write()
    write("Raw label spellings (before normalising):")
    write(raw[config.TARGET_COL].value_counts(dropna=False).to_string())
    write()
    write("Data types after cleaning:")
    write(clean.dtypes.to_string())
    write()
    write("Missing values after cleaning (%):")
    missing = (clean.isna().mean() * 100).round(1)
    write(missing[missing > 0].sort_values(ascending=False).to_string())
    write()
    write("Target balance (cleaned):")
    write(clean[config.TARGET_COL].value_counts(normalize=True).round(3).to_string())
    write()
    write("Numeric summary (cleaned):")
    numeric_cols = [config.PRICE_COL, config.HELPFUL_VOTES_COL, config.TOTAL_VOTES_COL, config.N_AUTHORS_COL]
    write(clean[numeric_cols].describe().round(2).to_string())
    write()
    write("Popularity rate by main category:")
    rate = (clean.groupby(config.MAIN_CATEGORY_COL)[config.TARGET_COL]
            .apply(lambda s: (s == config.POSITIVE_LABEL).mean())
            .sort_values(ascending=False).round(3))
    write(rate.to_string())
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def plot_target_balance(clean: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.countplot(data=clean, x=config.TARGET_COL, hue=config.TARGET_COL, legend=False, ax=ax)
    ax.set_title("Class balance")
    _save(fig, "01_target_balance.png")


def plot_helpfulness_by_category(features: pd.DataFrame) -> None:
    """Histogram of review helpfulness ratio for each category (one panel per category)."""
    data = features.dropna(subset=["helpfulness_ratio"])
    order = data[config.MAIN_CATEGORY_COL].value_counts().index
    grid = sns.FacetGrid(data, col=config.MAIN_CATEGORY_COL, col_wrap=4, col_order=order,
                         sharey=False, height=2.4, aspect=1.3)
    grid.map_dataframe(sns.histplot, x="helpfulness_ratio", bins=20, color="steelblue")
    grid.set_titles("{col_name}")
    grid.set_axis_labels("Helpfulness ratio", "Reviews")
    grid.figure.suptitle("Review helpfulness by book category", y=1.02)
    _save(grid.figure, "02_helpfulness_by_category.png")


def plot_popularity_by_category(clean: pd.DataFrame) -> None:
    rate = (clean.assign(is_popular=clean[config.TARGET_COL] == config.POSITIVE_LABEL)
            .groupby(config.MAIN_CATEGORY_COL)["is_popular"].mean().sort_values())
    fig, ax = plt.subplots(figsize=(7, 5))
    rate.plot.barh(ax=ax, color="seagreen")
    ax.set_xlabel("Share of popular books")
    ax.set_ylabel("")
    ax.set_title("Popularity rate by category")
    _save(fig, "03_popularity_by_category.png")


def plot_numeric_by_target(features: pd.DataFrame) -> None:
    """Compare key numeric features between popular and unpopular books."""
    columns = ["helpfulness_ratio", "log_total_votes", "log_price",
               "review_word_count", "description_word_count", "summary_word_count"]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for ax, col in zip(axes.ravel(), columns):
        sns.histplot(data=features, x=col, hue=config.TARGET_COL, bins=25,
                     stat="density", common_norm=False, element="step", ax=ax)
        ax.set_title(col)
    fig.suptitle("Numeric features by popularity", y=1.01)
    fig.tight_layout()
    _save(fig, "04_numeric_by_popularity.png")


def plot_correlations(features: pd.DataFrame) -> None:
    numeric = features[config.NUMERIC_FEATURES].copy()
    numeric["is_popular"] = (features[config.TARGET_COL] == config.POSITIVE_LABEL).astype(int)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(numeric.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Correlation of numeric features (incl. target)")
    _save(fig, "05_correlations.png")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run_eda(raw: pd.DataFrame, clean: pd.DataFrame) -> str:
    """Create every EDA artefact and return the text summary."""
    features = BookFeatureEngineer().transform(clean)

    plot_target_balance(clean)
    plot_helpfulness_by_category(features)
    plot_popularity_by_category(clean)
    plot_numeric_by_target(features)
    plot_correlations(features)

    summary = describe_data(raw, clean)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.REPORTS_DIR / "eda_summary.txt").write_text(summary)
    return summary
