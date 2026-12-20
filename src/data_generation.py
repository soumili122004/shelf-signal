"""
Synthetic dataset generator.

Creates a realistic *and deliberately messy* `books.csv` that follows the same
schema as the Amazon book-reviews data commonly used for this task:

    title, price, review/helpfulness, review/summary, review/text,
    description, authors, categories, popularity

How the data is simulated
-------------------------
Each book gets a hidden "appeal" score. The popularity label and every
observable column (helpfulness votes, review wording, description length,
price, ...) are drawn *noisily* from that hidden score. A model therefore has
to combine several weak signals to predict popularity well, just like with
real data.

Messiness that the cleaning step must handle:
    * prices stored as text: "12.99", "$12.99", "USD 12.99", "N/A", ""
    * helpfulness stored as a fraction string: "7/9", "0/0"
    * authors / categories stored as list-like strings: "['Fiction']"
    * missing descriptions, categories and authors
    * labels with inconsistent case / whitespace: " popular", "UNPOPULAR "
    * duplicated rows and a few rows with no label at all
    * stray whitespace around titles

Run directly to (re)create the files:
    python -m src.data_generation --n-samples 4000
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src import config

# ---------------------------------------------------------------------------
# Vocabulary used to build the fake catalog
# ---------------------------------------------------------------------------

# category -> (share of catalog, base popularity rate, noun, topic)
CATEGORIES = {
    "Fiction":                   (0.26, 0.62, "novel", "the characters"),
    "Juvenile Fiction":          (0.10, 0.58, "story", "young readers"),
    "Religion":                  (0.08, 0.55, "book", "faith"),
    "Biography & Autobiography": (0.09, 0.50, "biography", "the subject's life"),
    "History":                   (0.09, 0.45, "history book", "the period"),
    "Self-Help":                 (0.06, 0.50, "guide", "personal growth"),
    "Business & Economics":      (0.07, 0.40, "guide", "management"),
    "Cooking":                   (0.05, 0.45, "cookbook", "home cooking"),
    "Computers":                 (0.06, 0.30, "manual", "programming"),
    "Science":                   (0.06, 0.35, "book", "the science"),
    "Poetry":                    (0.04, 0.30, "collection", "poetry"),
    "Travel":                    (0.04, 0.35, "guidebook", "the destination"),
}

POSITIVE_SENTENCES = [
    "I absolutely loved this {noun}.",
    "One of the best {noun}s I have read in years.",
    "Highly recommended to anyone interested in {topic}.",
    "The author writes with clarity and warmth.",
    "I could not put it down.",
    "A wonderful, inspiring read.",
    "Brilliantly written and well researched.",
    "I have already bought copies for my friends.",
    "Engaging from the first page to the last.",
    "Five stars, a true classic.",
    "The insights into {topic} are fantastic.",
]
NEGATIVE_SENTENCES = [
    "I was disappointed by this {noun}.",
    "The writing felt flat and repetitive.",
    "I struggled to finish it.",
    "Not worth the price.",
    "Poorly edited, with many errors.",
    "The coverage of {topic} is shallow and outdated.",
    "Boring and predictable.",
    "I expected much more from this author.",
    "Would not recommend it.",
]
NEUTRAL_SENTENCES = [
    "The book covers {topic} in some detail.",
    "It arrived on time and in good condition.",
    "Some chapters are stronger than others.",
    "It is an average {noun}, nothing special.",
    "I read it for a book club.",
    "The cover is nice.",
]

POSITIVE_SUMMARIES = ["Amazing!", "A must read", "Loved it", "Excellent book",
                      "Wonderful and inspiring", "Great read", "Five stars"]
NEGATIVE_SUMMARIES = ["Disappointing", "Not worth it", "Boring", "Waste of money",
                      "Could be better", "Did not enjoy it"]
NEUTRAL_SUMMARIES = ["Okay", "Decent read", "Average book", "It was fine", "Mixed feelings"]

DESCRIPTION_SENTENCES = [
    "This {adj} {noun} explores {topic}.",
    "A {adj} journey through {topic}.",
    "Perfect for readers who enjoy {topic}.",
    "Includes a new introduction and updated notes.",
    "Packed with practical examples and illustrations.",
    "The author draws on years of experience.",
    "Now available in a revised edition.",
]
PRESTIGE_SENTENCES = [
    "From the bestselling, award-winning author.",
    "A beloved classic, now with a new foreword.",
    "Praised by critics around the world.",
]
ADJECTIVES = ["fascinating", "thoughtful", "remarkable", "concise", "sweeping",
              "practical", "moving", "detailed", "timeless", "bold"]

TITLE_WORDS_A = ["The", "A", "Secrets of", "Beyond", "Inside", "Return to", "Letters from"]
TITLE_WORDS_B = ["Silent", "Golden", "Hidden", "Last", "Broken", "Endless", "Modern",
                 "Little", "Wild", "Forgotten", "Practical", "Complete"]
TITLE_WORDS_C = ["River", "Kingdom", "Garden", "Journey", "Code", "Kitchen", "Empire",
                 "Prayer", "Mind", "Ocean", "Road", "Dream", "Handbook", "Life"]

FIRST_NAMES = ["James", "Mary", "John", "Linda", "Robert", "Susan", "Michael", "Karen",
               "David", "Emily", "Daniel", "Sarah", "Paul", "Anna", "Mark", "Laura"]
LAST_NAMES = ["Smith", "Johnson", "Brown", "Taylor", "Lee", "Walker", "Hall", "Young",
              "King", "Wright", "Green", "Baker", "Adams", "Nelson", "Carter", "Clark"]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


# ---------------------------------------------------------------------------
# Column builders (one small function per column keeps things readable)
# ---------------------------------------------------------------------------

def _make_review(rng, appeal: float, noun: str, topic: str) -> tuple[str, str]:
    """Return (summary, review_text). Higher appeal -> more positive sentences."""
    p_positive = _sigmoid(1.4 * appeal)
    n_sentences = rng.integers(2, 8)
    sentences = []
    for _ in range(n_sentences):
        draw = rng.random()
        if draw < 0.25:                           # neutral filler, no signal
            pool = NEUTRAL_SENTENCES
        elif rng.random() < p_positive:
            pool = POSITIVE_SENTENCES
        else:
            pool = NEGATIVE_SENTENCES
        sentences.append(rng.choice(pool).format(noun=noun, topic=topic))

    summary_draw = rng.random()
    if summary_draw < 0.3:
        summary = rng.choice(NEUTRAL_SUMMARIES)
    elif rng.random() < p_positive:
        summary = rng.choice(POSITIVE_SUMMARIES)
    else:
        summary = rng.choice(NEGATIVE_SUMMARIES)
    return summary, " ".join(sentences)


def _make_description(rng, appeal: float, noun: str, topic: str):
    """Return a description, or NaN (missing) for ~15% of books."""
    if rng.random() < 0.15:
        return np.nan
    n_sentences = max(1, int(rng.poisson(2.5 + 0.6 * appeal)))
    sentences = [
        rng.choice(DESCRIPTION_SENTENCES).format(adj=rng.choice(ADJECTIVES), noun=noun, topic=topic)
        for _ in range(n_sentences)
    ]
    if rng.random() < _sigmoid(appeal - 1.0):     # prestige wording is a weak signal
        sentences.insert(0, rng.choice(PRESTIGE_SENTENCES))
    return " ".join(sentences)


def _make_helpfulness(rng, appeal: float) -> str:
    """Return a 'helpful/total' string. Most reviews skew toward fully helpful."""
    total = int(rng.poisson(np.exp(1.0 + 0.45 * appeal)))
    helpful = int(rng.binomial(total, _sigmoid(1.6 + 0.9 * appeal))) if total else 0
    return f"{helpful}/{total}"


def _make_price(rng, appeal: float):
    """Return a price in one of several messy text formats (or missing)."""
    value = round(float(np.exp(rng.normal(np.log(16), 0.55) - 0.08 * appeal)), 2)
    fmt = rng.random()
    if fmt < 0.08:
        return np.nan
    if fmt < 0.11:
        return rng.choice(["N/A", "", "unknown"])
    if fmt < 0.30:
        return f"${value:.2f}"
    if fmt < 0.38:
        return f"USD {value:.2f}"
    return f"{value:.2f}"


def _make_authors(rng):
    if rng.random() < 0.05:
        return np.nan
    n = 1 if rng.random() < 0.8 else int(rng.integers(2, 4))
    names = [f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}" for _ in range(n)]
    return str(names)                             # e.g. "['Mary Smith']"


def _make_title(rng) -> str:
    title = f"{rng.choice(TITLE_WORDS_A)} {rng.choice(TITLE_WORDS_B)} {rng.choice(TITLE_WORDS_C)}"
    # Stray whitespace that cleaning should strip.
    return f"  {title} " if rng.random() < 0.05 else title


def _messy_label(rng, is_popular: bool) -> str:
    label = config.POSITIVE_LABEL if is_popular else config.NEGATIVE_LABEL
    draw = rng.random()
    if draw < 0.03:
        return f" {label.lower()}"
    if draw < 0.05:
        return f"{label.upper()} "
    return label


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_books(n_samples: int = 4000, labelled: bool = True,
                   random_state: int = config.RANDOM_STATE) -> pd.DataFrame:
    """Generate a messy synthetic books dataset.

    Args:
        n_samples: number of unique books before duplicates are injected.
        labelled: if False, the popularity column is omitted (books to score).
        random_state: seed for full reproducibility.
    """
    rng = np.random.default_rng(random_state)
    names = list(CATEGORIES)
    shares = np.array([CATEGORIES[c][0] for c in names])
    shares = shares / shares.sum()

    rows = []
    for _ in range(n_samples):
        category = str(rng.choice(names, p=shares))   # plain str, not np.str_, so the CSV repr is clean
        _, base_rate, noun, topic = CATEGORIES[category]

        # Hidden appeal score: drives both the label and the observable columns.
        appeal = rng.normal()
        p_popular = _sigmoid(np.log(base_rate / (1 - base_rate)) + 2.2 * appeal)
        is_popular = rng.random() < p_popular

        summary, review_text = _make_review(rng, appeal, noun, topic)
        row = {
            config.TITLE_COL: _make_title(rng),
            config.PRICE_COL: _make_price(rng, appeal),
            config.HELPFULNESS_COL: _make_helpfulness(rng, appeal),
            config.SUMMARY_COL: summary,
            config.REVIEW_TEXT_COL: review_text,
            config.DESCRIPTION_COL: _make_description(rng, appeal, noun, topic),
            config.AUTHORS_COL: _make_authors(rng),
            config.CATEGORIES_COL: np.nan if rng.random() < 0.03 else str([category]),
        }
        if labelled:
            row[config.TARGET_COL] = _messy_label(rng, is_popular)
        rows.append(row)

    df = pd.DataFrame(rows)

    if labelled:
        # Inject ~1.5% exact duplicates and a handful of unlabelled rows.
        duplicates = df.sample(frac=0.015, random_state=random_state)
        df = pd.concat([df, duplicates], ignore_index=True)
        missing_idx = df.sample(n=min(12, len(df)), random_state=random_state + 1).index
        df.loc[missing_idx, config.TARGET_COL] = np.nan
        df = df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)

    return df


def save_datasets(n_samples: int = 4000, n_new: int = 25,
                  train_path: Path = config.RAW_DATA_PATH,
                  new_path: Path = config.NEW_BOOKS_PATH) -> None:
    """Write the labelled training file and a small unlabelled 'new books' file."""
    train_path.parent.mkdir(parents=True, exist_ok=True)
    generate_books(n_samples).to_csv(train_path, index=False)
    generate_books(n_new, labelled=False, random_state=config.RANDOM_STATE + 100).to_csv(new_path, index=False)
    print(f"Saved {train_path} and {new_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate the synthetic books dataset.")
    parser.add_argument("--n-samples", type=int, default=4000)
    args = parser.parse_args()
    save_datasets(args.n_samples)
