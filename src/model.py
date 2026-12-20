"""
Model construction and hyper-parameter tuning.

The full model is a single sklearn Pipeline:

    raw (type-corrected) DataFrame
        -> BookFeatureEngineer   (derived numeric columns)
        -> ColumnTransformer     (impute / scale / one-hot / TF-IDF)
        -> classifier            (chosen and tuned by grid search)

Grid search swaps the classifier step itself, so a single search compares
Logistic Regression, a Linear SVM and a Random Forest, each with its own
parameter grid, using stratified cross-validation on the training data only.
"""

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src import config
from src.features import BookFeatureEngineer, build_preprocessor, make_text_vectorizer


def build_pipeline(classifier=None) -> Pipeline:
    """Assemble the end-to-end pipeline. Defaults to logistic regression."""
    if classifier is None:
        classifier = LogisticRegression(max_iter=2000, random_state=config.RANDOM_STATE)
    return Pipeline([
        ("engineer", BookFeatureEngineer()),
        ("preprocess", build_preprocessor()),
        ("classifier", classifier),
    ])


def get_param_grid(quick: bool = False) -> list[dict]:
    """Search space: one dict per candidate model.

    Keys follow sklearn's "<step>__<sub-step>__<param>" naming, e.g.
    "preprocess__review_text__max_features" tunes the review TF-IDF vocabulary.

    Args:
        quick: use a much smaller grid (handy for tests and fast iterations).
    """
    rs = config.RANDOM_STATE
    # Feature-selection choice: keep the title TF-IDF block, or drop it entirely
    # (short titles often add more noise than signal).
    title_options = [make_text_vectorizer(), "drop"]

    if quick:
        return [{
            "classifier": [LogisticRegression(max_iter=2000, random_state=rs)],
            "classifier__C": [1.0],
        }]

    return [
        {   # Linear model with probabilities; usually strong on TF-IDF features.
            "classifier": [LogisticRegression(max_iter=3000, random_state=rs)],
            "classifier__C": [0.1, 0.3, 1.0, 3.0],
            "preprocess__review_text__ngram_range": [(1, 1), (1, 2)],
            "preprocess__review_text__max_features": [2000, None],
            "preprocess__title": title_options,
        },
        {   # Linear SVM: margin-based, robust in high dimensions.
            "classifier": [LinearSVC(random_state=rs)],
            "classifier__C": [0.01, 0.03, 0.1, 0.3],
            "preprocess__review_text__ngram_range": [(1, 1), (1, 2)],
            "preprocess__title": title_options,
        },
        {   # Non-linear ensemble for comparison.
            "classifier": [RandomForestClassifier(n_jobs=-1, random_state=rs)],
            "classifier__n_estimators": [300],
            "classifier__max_depth": [None, 40],
            "classifier__min_samples_leaf": [1, 3],
            "classifier__max_features": ["sqrt"],
        },
    ]


def baseline_score(X: pd.DataFrame, y: pd.Series) -> float:
    """Cross-validated accuracy of always predicting the majority class."""
    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    dummy = DummyClassifier(strategy="most_frequent")
    return cross_val_score(dummy, X, y, cv=cv, scoring=config.SCORING).mean()


def tune_model(X_train: pd.DataFrame, y_train: pd.Series, quick: bool = False,
               n_jobs: int = -1) -> GridSearchCV:
    """Run the grid search and return the fitted search object.

    `search.best_estimator_` is the winning pipeline, refitted on all training data.
    """
    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    search = GridSearchCV(
        estimator=build_pipeline(),
        param_grid=get_param_grid(quick),
        scoring=config.SCORING,
        cv=cv,
        n_jobs=n_jobs,
        refit=True,
        verbose=0,
    )
    search.fit(X_train, y_train)
    return search


def summarize_search(search: GridSearchCV) -> pd.DataFrame:
    """Best cross-validated score per model family, sorted best first."""
    results = pd.DataFrame(search.cv_results_)
    results["model"] = results["param_classifier"].map(lambda est: type(est).__name__)
    best_rows = results.loc[results.groupby("model")["mean_test_score"].idxmax()]
    summary = best_rows[["model", "mean_test_score", "std_test_score", "mean_fit_time", "params"]]
    summary = summary.rename(columns={"mean_test_score": "cv_accuracy", "std_test_score": "cv_std"})
    # The estimator object inside params is noisy; keep only the tuned values.
    summary["params"] = summary["params"].map(
        lambda p: {k: v for k, v in p.items() if k != "classifier"}
    )
    return summary.sort_values("cv_accuracy", ascending=False).reset_index(drop=True)
