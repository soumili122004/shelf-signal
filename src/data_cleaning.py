"""
Data loading and cleaning (type correction).

Raw catalog data rarely arrives in model-ready types. This module converts
every column into the type it *should* have:

    price               "$12.99" / "USD 12.99" / "N/A"  ->  float (12.99 / NaN)
    review/helpfulness  "7/9"                          ->  helpful_votes=7, total_votes=9
    categories          "['Fiction']"                  ->  main_category="Fiction"
    authors             "['A', 'B']"                   ->  n_authors=2
    popularity          " popular" / "UNPOPULAR "      ->  "Popular" / "Unpopular"
    free text           "  text  " / ""                ->  "text" / NaN

All conversions here are row-by-row, so applying them before the train/test
split cannot leak information. Anything that *learns* from the data
(imputation, scaling, vocabularies) happens later, inside the sklearn pipeline.
"""

import ast
import re

import numpy as np
import pandas as pd

from src import config

_NUMBER_PATTERN = re.compile(r"[-+]?\d*\.?\d+")


# ---------------------------------------------------------------------------
# Single-value parsers (small and easy to unit test)
# ---------------------------------------------------------------------------

def parse_price(value) -> float:
    """Extract a numeric price from messy text. Returns NaN if none is found."""
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float)):
        return float(value)
    match = _NUMBER_PATTERN.search(str(value).replace(",", ""))
    return float(match.group()) if match else np.nan


def parse_helpfulness(value) -> tuple[float, float]:
    """Split a 'helpful/total' string into two numbers, e.g. '7/9' -> (7.0, 9.0)."""
    if pd.isna(value):
        return np.nan, np.nan
    parts = str(value).split("/")
    if len(parts) != 2:
        return np.nan, np.nan
    try:
        helpful, total = float(parts[0]), float(parts[1])
    except ValueError:
        return np.nan, np.nan
    # A review cannot have more helpful votes than total votes.
    if helpful < 0 or total < 0 or helpful > total:
        return np.nan, np.nan
    return helpful, total


def parse_list_string(value) -> list[str]:
    """Turn a list-like string such as "['A', 'B']" into a Python list."""
    if pd.isna(value) or str(value).strip() == "":
        return []
    text = str(value).strip()
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, (list, tuple)):
            return [str(item).strip() for item in parsed if str(item).strip()]
    except (ValueError, SyntaxError):
        pass
    # Fallback: treat a plain string as a single item.
    return [text.strip("[]'\" ")]


def normalize_label(value):
    """Map label variants (case/whitespace) to the canonical labels."""
    if pd.isna(value):
        return np.nan
    text = str(value).strip().lower()
    if text == config.POSITIVE_LABEL.lower():
        return config.POSITIVE_LABEL
    if text == config.NEGATIVE_LABEL.lower():
        return config.NEGATIVE_LABEL
    return np.nan


# ---------------------------------------------------------------------------
# DataFrame-level functions
# ---------------------------------------------------------------------------

def load_raw_data(path=config.RAW_DATA_PATH) -> pd.DataFrame:
    """Read the raw CSV. Everything is read as text first so we control the conversion."""
    return pd.read_csv(path, dtype=str, keep_default_na=True)


def fix_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Convert raw columns to proper types and add the parsed helper columns.

    Works on both labelled (training) and unlabelled (new) data.
    """
    df = df.copy()

    # 1. Free text: strip whitespace and treat empty strings as missing.
    for col in config.TEXT_FEATURES:
        if col in df.columns:
            df[col] = df[col].astype("string").str.strip().replace("", pd.NA)

    # 2. Price: text -> float.
    if config.PRICE_COL in df.columns:
        df[config.PRICE_COL] = df[config.PRICE_COL].map(parse_price).astype(float)

    # 3. Helpfulness: "7/9" -> two numeric columns.
    if config.HELPFULNESS_COL in df.columns:
        parsed = df[config.HELPFULNESS_COL].map(parse_helpfulness)
        df[config.HELPFUL_VOTES_COL] = parsed.str[0].astype(float)
        df[config.TOTAL_VOTES_COL] = parsed.str[1].astype(float)

    # 4. Categories: list-string -> main (first) category, "Unknown" if missing.
    if config.CATEGORIES_COL in df.columns:
        categories = df[config.CATEGORIES_COL].map(parse_list_string)
        df[config.MAIN_CATEGORY_COL] = categories.map(lambda cats: cats[0] if cats else "Unknown")
    else:
        df[config.MAIN_CATEGORY_COL] = "Unknown"

    # 5. Authors: list-string -> number of authors.
    if config.AUTHORS_COL in df.columns:
        df[config.N_AUTHORS_COL] = df[config.AUTHORS_COL].map(parse_list_string).map(len).astype(float)
        df.loc[df[config.N_AUTHORS_COL] == 0, config.N_AUTHORS_COL] = np.nan

    # 6. Target label: normalise spelling.
    if config.TARGET_COL in df.columns:
        df[config.TARGET_COL] = df[config.TARGET_COL].map(normalize_label)

    return df


def clean_training_data(df: pd.DataFrame) -> pd.DataFrame:
    """Full cleaning for labelled data: fix types, drop duplicates and unlabelled rows."""
    df = fix_dtypes(df)
    df = df.drop_duplicates()
    df = df.dropna(subset=[config.TARGET_COL])
    return df.reset_index(drop=True)


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate features (X) from the label (y). y is 1 for Popular, 0 for Unpopular."""
    X = df.drop(columns=[config.TARGET_COL])
    y = (df[config.TARGET_COL] == config.POSITIVE_LABEL).astype(int)
    return X, y
