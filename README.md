# Book Popularity Predictor

Predict whether a book in an online catalog will be **Popular** or **Unpopular**
from mixed, messy data: free text (title, description, review summary and text),
numbers (price, helpfulness votes) and list-like categorical fields (authors, categories).

The project covers the full ML workflow in one reusable scikit-learn pipeline:
quick EDA, type correction, text + numeric feature engineering, model comparison,
hyper-parameter tuning, evaluation and scoring of new books.

## Project structure

```
book_popularity/
├── main.py                     # Runs the whole workflow end to end
├── requirements.txt
├── pytest.ini
├── data/raw/
│   ├── books.csv               # Labelled training data (generated if missing)
│   └── new_books.csv           # Unlabelled books to score
├── src/
│   ├── config.py               # Paths, column names, global settings (edit this to adapt)
│   ├── data_generation.py      # Builds a realistic, deliberately messy synthetic dataset
│   ├── data_cleaning.py        # Loading + type correction (price, "7/9", "['Fiction']", labels)
│   ├── eda.py                  # Quick EDA: text summary + figures
│   ├── features.py             # BookFeatureEngineer + ColumnTransformer (TF-IDF, scaling, one-hot)
│   ├── model.py                # Pipeline, search space, grid search, model comparison
│   ├── evaluate.py             # Test metrics, confusion matrix, ROC, top features, reports
│   └── predict.py              # Score new books with the saved model (CLI)
├── webapp/                     # Interactive web page ("Shelf Signal")
│   ├── app.py                  # Flask app + JSON API
│   ├── predictor.py            # Form -> prediction, catalog percentile, per-book explanation
│   ├── insights.py             # Dashboard data (category stats, histograms, reports)
│   ├── templates/index.html    # Page structure
│   └── static/
│       ├── css/style.css       # Calm light/dark theme
│       └── js/                 # main, api, theme, charts, predictor, dashboard modules
├── tests/                      # Unit tests, pipeline smoke tests, API tests
└── outputs/                    # Created by main.py
    ├── figures/                # 01–08 *.png
    ├── models/                 # book_popularity_model.joblib
    └── reports/                # eda_summary.txt, model_report.txt, metrics.json, ...
```

## Quick start

```bash
pip install -r requirements.txt

python main.py                 # full run: data -> EDA -> tuning -> evaluation -> saved model
python -m src.predict          # score data/raw/new_books.csv with the saved model
python -m webapp.app           # interactive web page at http://127.0.0.1:5050
python -m pytest               # run the tests
```

## Web app

`python -m webapp.app` (after `python main.py`) serves **Shelf Signal**, a single-page
interface on top of the saved pipeline:

- **Predict**: describe a book, or load an example or a random catalog book. The verdict
  updates as you type. It shows a percentile gauge ("scores higher than X% of the catalog")
  and the words and signals that lifted the book up or held it back.
- **Explore**: helpfulness histograms per category, popularity rate by category
  (click a bar to drill in), the vote-count trend, and a summary of the data cleaning.
- **Model**: test metrics, model comparison against the baseline, an interactive confusion
  matrix and the strongest signals toward each class.
- **Pipeline**: an expandable walkthrough of every step.

The theme is deliberately calm: sage green, dusty blue and warm linen, with soft clay
instead of alarm-red for negative results. It has gentle motion that respects
"reduce motion", and a light/dark toggle that follows the system setting by default.
Charts use Chart.js from a CDN.

API endpoints: `GET /api/insights`, `GET /api/categories`, `GET /api/random-book`,
`POST /api/predict` (JSON body with `title`, `category`, `price`, `authors`,
`helpful_votes`, `total_votes`, `review_summary`, `review_text`, `description`).

Useful flags for `main.py`:

| Flag | Effect |
|------|--------|
| `--quick` | Tiny search grid for a fast sanity check |
| `--skip-eda` | Skip the EDA figures |
| `--regenerate --n-samples 8000` | Rebuild the synthetic dataset with more rows |
| `--data path/to/books.csv` | Train on your own catalog |

Score any CSV with the same columns:

```bash
python -m src.predict --input my_reading_list.csv --output my_predictions.csv
```

## The data

The schema matches the Amazon book-reviews data commonly used for this task:

| Column | Raw format | After cleaning |
|--------|-----------|----------------|
| `title`, `description`, `review/summary`, `review/text` | free text, stray spaces, blanks | stripped strings, blanks → missing |
| `price` | `"12.99"`, `"$12.99"`, `"USD 12.99"`, `"N/A"` | `float` |
| `review/helpfulness` | `"7/9"` (helpful / total votes) | `helpful_votes`, `total_votes` (`float`) |
| `categories` | `"['Fiction']"` | `main_category` (string, `"Unknown"` if missing) |
| `authors` | `"['A', 'B']"` | `n_authors` |
| `popularity` | `"Popular"`, `" popular"`, `"UNPOPULAR "` | `"Popular"` / `"Unpopular"` → 1 / 0 |

No dataset was provided, so `src/data_generation.py` creates a realistic synthetic
one. Each book has a hidden "appeal" score that drives both the label and, *noisily*,
every observable column. Because the label itself is random given that score,
even a perfect model is capped at about **79.5% accuracy** on this data.

**Using real data:** put a CSV with the columns above at `data/raw/books.csv`
(or pass `--data`). If your column names differ, change them in `src/config.py`.

## How the pipeline works

```
raw CSV ──► fix_dtypes()               row-wise type correction (no leakage)
        ──► BookFeatureEngineer        helpfulness ratio, log(votes), log(price),
                                       word counts
        ──► ColumnTransformer
              numeric      median impute (+ missing flags) → standard scale
              categorical  one-hot (rare categories grouped, unknowns tolerated)
              text         one TF-IDF block per text column (uni/bi-grams)
        ──► classifier                 chosen by grid search
```

All learned steps (imputation, scaling, vocabularies) are fitted inside
cross-validation folds, so test data never leaks into training. The saved
`.joblib` file is the *entire* pipeline, so new raw books only need `fix_dtypes()`
before `model.predict()` (`src/predict.py` does this for you).

**Tuning.** `GridSearchCV` (5-fold stratified, accuracy) compares Logistic Regression,
Linear SVM and Random Forest. It also tunes TF-IDF settings and whether to keep
the title text block at all.

## Results (synthetic data, 4,000 books, 20% held-out test set)

| Model | CV accuracy |
|-------|-------------|
| Majority-class baseline | 0.522 |
| Random Forest | 0.721 |
| Logistic Regression | 0.729 |
| **Linear SVM (selected)** | **0.732** |

Held-out test set: **accuracy 0.731**, precision 0.733, recall 0.685, F1 0.708,
ROC-AUC 0.802. That is roughly 92% of the 79.5% ceiling. Selected settings:
`C=0.03`, unigram review TF-IDF, title text dropped.

Takeaways:

- **Review wording is the strongest signal** ("loved", "fantastic" vs. "disappointed",
  "shallow"), followed by category and the number of helpfulness votes.
- **Dropping the title TF-IDF block improved accuracy.** Short titles mostly added noise
  the model latched onto.
- **Stop-word removal hides negation.** `"not"` is an English stop word, so
  "would not recommend" becomes "recommend", which ends up as a *negative* feature.
  On real reviews, try `stop_words=None` with bigrams to capture "not worth" and
  "not recommend".
- Helpfulness ratios pile up near 1.0 in every category (see
  `02_helpfulness_by_category.png`). That is why vote *volume* is more informative
  than the ratio itself.

## Outputs

| File | What it shows |
|------|---------------|
| `figures/01_target_balance.png` | Class balance |
| `figures/02_helpfulness_by_category.png` | Helpfulness-ratio histograms per category |
| `figures/03_popularity_by_category.png` | Share of popular books per category |
| `figures/04_numeric_by_popularity.png` | Numeric feature distributions by class |
| `figures/05_correlations.png` | Correlation heatmap incl. target |
| `figures/06_confusion_matrix.png`, `07_roc_curve.png` | Test-set performance |
| `figures/08_top_features.png` | Strongest features toward each class |
| `reports/model_report.txt`, `metrics.json`, `model_comparison.csv` | Metrics and model comparison |
| `reports/new_book_predictions.csv` | Predictions for `new_books.csv`, with a ranking score |
