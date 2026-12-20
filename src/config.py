"""
Central configuration for the project.

Every path, column name and global setting lives here so the rest of the
code never hard-codes them. To adapt the project to a different catalog,
this is usually the only file you need to edit.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "books.csv"          # labelled training data
NEW_BOOKS_PATH = DATA_DIR / "raw" / "new_books.csv"     # unlabelled books to score

OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"
MODELS_DIR = OUTPUT_DIR / "models"
REPORTS_DIR = OUTPUT_DIR / "reports"

MODEL_PATH = MODELS_DIR / "book_popularity_model.joblib"

# ---------------------------------------------------------------------------
# Reproducibility and evaluation settings
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.2      # share of rows held out for the final, untouched test
CV_FOLDS = 5         # folds used during hyper-parameter tuning
SCORING = "accuracy"

# ---------------------------------------------------------------------------
# Raw column names (as they appear in books.csv)
# ---------------------------------------------------------------------------
TITLE_COL = "title"
PRICE_COL = "price"
HELPFULNESS_COL = "review/helpfulness"   # stored as a string such as "7/9"
SUMMARY_COL = "review/summary"
REVIEW_TEXT_COL = "review/text"
DESCRIPTION_COL = "description"
AUTHORS_COL = "authors"                  # stored as a list-like string "['A', 'B']"
CATEGORIES_COL = "categories"            # stored as a list-like string "['Fiction']"
TARGET_COL = "popularity"

POSITIVE_LABEL = "Popular"
NEGATIVE_LABEL = "Unpopular"

# ---------------------------------------------------------------------------
# Columns created during cleaning / feature engineering
# ---------------------------------------------------------------------------
HELPFUL_VOTES_COL = "helpful_votes"      # numerator of "7/9"
TOTAL_VOTES_COL = "total_votes"          # denominator of "7/9"
MAIN_CATEGORY_COL = "main_category"
N_AUTHORS_COL = "n_authors"

# Free-text columns, each turned into its own TF-IDF block.
TEXT_FEATURES = [REVIEW_TEXT_COL, SUMMARY_COL, DESCRIPTION_COL, TITLE_COL]

# Numeric features fed to the model (built by BookFeatureEngineer).
NUMERIC_FEATURES = [
    "helpfulness_ratio",
    "log_total_votes",
    "log_price",
    "review_word_count",
    "summary_word_count",
    "description_word_count",
    "title_word_count",
    N_AUTHORS_COL,
]

# Low-cardinality categorical features (one-hot encoded).
CATEGORICAL_FEATURES = [MAIN_CATEGORY_COL]
