"""Unit tests for the type-correction helpers in src/data_cleaning.py."""

import numpy as np
import pandas as pd
import pytest

from src import config
from src.data_cleaning import (
    clean_training_data,
    fix_dtypes,
    normalize_label,
    parse_helpfulness,
    parse_list_string,
    parse_price,
)


@pytest.mark.parametrize("raw, expected", [
    ("12.99", 12.99),
    ("$12.99", 12.99),
    ("USD 8.50", 8.50),
    ("1,299.00", 1299.0),
    (7, 7.0),
])
def test_parse_price_valid(raw, expected):
    assert parse_price(raw) == pytest.approx(expected)


@pytest.mark.parametrize("raw", ["N/A", "", "unknown", None, np.nan])
def test_parse_price_missing(raw):
    assert np.isnan(parse_price(raw))


def test_parse_helpfulness_valid():
    assert parse_helpfulness("7/9") == (7.0, 9.0)
    assert parse_helpfulness("0/0") == (0.0, 0.0)


@pytest.mark.parametrize("raw", ["9/7", "abc", "1/2/3", None])
def test_parse_helpfulness_invalid(raw):
    helpful, total = parse_helpfulness(raw)
    assert np.isnan(helpful) and np.isnan(total)


def test_parse_list_string():
    assert parse_list_string("['Fiction']") == ["Fiction"]
    assert parse_list_string("['A', 'B']") == ["A", "B"]
    assert parse_list_string("Fiction") == ["Fiction"]
    assert parse_list_string(np.nan) == []


def test_normalize_label():
    assert normalize_label(" popular") == config.POSITIVE_LABEL
    assert normalize_label("UNPOPULAR ") == config.NEGATIVE_LABEL
    assert pd.isna(normalize_label("maybe"))


def _raw_frame() -> pd.DataFrame:
    row = {
        config.TITLE_COL: "  A Book ",
        config.PRICE_COL: "$10.00",
        config.HELPFULNESS_COL: "3/4",
        config.SUMMARY_COL: "Great",
        config.REVIEW_TEXT_COL: "Loved it.",
        config.DESCRIPTION_COL: "",
        config.AUTHORS_COL: "['X Y', 'Z W']",
        config.CATEGORIES_COL: "['Fiction']",
        config.TARGET_COL: " popular",
    }
    unlabelled = {**row, config.TITLE_COL: "Other", config.TARGET_COL: np.nan}
    return pd.DataFrame([row, row, unlabelled])


def test_fix_dtypes_converts_columns():
    clean = fix_dtypes(_raw_frame())
    first = clean.iloc[0]
    assert first[config.TITLE_COL] == "A Book"
    assert first[config.PRICE_COL] == 10.0
    assert (first[config.HELPFUL_VOTES_COL], first[config.TOTAL_VOTES_COL]) == (3.0, 4.0)
    assert first[config.MAIN_CATEGORY_COL] == "Fiction"
    assert first[config.N_AUTHORS_COL] == 2
    assert pd.isna(first[config.DESCRIPTION_COL])            # empty string -> missing
    assert first[config.TARGET_COL] == config.POSITIVE_LABEL


def test_clean_training_data_drops_duplicates_and_unlabelled():
    clean = clean_training_data(_raw_frame())
    assert len(clean) == 1
