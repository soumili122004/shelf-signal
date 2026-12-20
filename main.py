"""
End-to-end workflow for the book-popularity predictor.

    1. Load data           (generate the synthetic dataset if none exists)
    2. Clean / fix types   (prices, helpfulness fractions, list strings, labels)
    3. Quick EDA           (text report + figures)
    4. Train / test split  (stratified, test set kept untouched until the end)
    5. Tune the pipeline   (grid search over models and feature settings)
    6. Evaluate            (test metrics, confusion matrix, ROC, top features)
    7. Save the model and score a file of new, unlabelled books

Usage:
    python main.py                       # full run
    python main.py --quick               # tiny grid, for a fast sanity check
    python main.py --data path/to.csv    # use your own catalog (same columns)
    python main.py --regenerate          # rebuild the synthetic dataset
"""

import argparse
import logging
import time
import warnings
from pathlib import Path

import joblib
from sklearn.model_selection import train_test_split

from src import config
from src.data_cleaning import clean_training_data, load_raw_data, split_features_target
from src.data_generation import save_datasets
from src.eda import run_eda
from src.evaluate import evaluate_model, plot_top_features, save_report, top_features
from src.model import baseline_score, summarize_search, tune_model
from src.predict import predict_popularity

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("book_popularity")

# numpy 2 linked against Apple Accelerate (macOS) raises spurious floating-point
# warnings inside matmul even when the result is finite. They carry no information.
warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate the book-popularity predictor.")
    parser.add_argument("--data", type=Path, default=config.RAW_DATA_PATH, help="Labelled CSV to train on.")
    parser.add_argument("--regenerate", action="store_true", help="Recreate the synthetic dataset.")
    parser.add_argument("--n-samples", type=int, default=4000, help="Rows to generate (synthetic data only).")
    parser.add_argument("--quick", action="store_true", help="Use a tiny search grid.")
    parser.add_argument("--skip-eda", action="store_true", help="Skip EDA figures.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    start = time.time()

    # 1. Load -----------------------------------------------------------------
    if args.data == config.RAW_DATA_PATH and (args.regenerate or not args.data.exists()):
        log.info("Generating synthetic dataset (%d rows)...", args.n_samples)
        save_datasets(args.n_samples)
    raw = load_raw_data(args.data)
    log.info("Loaded %s with shape %s", args.data, raw.shape)

    # 2. Clean ----------------------------------------------------------------
    clean = clean_training_data(raw)
    log.info("Cleaned data: %d rows kept (%d removed as duplicates/unlabelled)",
             len(clean), len(raw) - len(clean))

    # 3. EDA ------------------------------------------------------------------
    if not args.skip_eda:
        print(run_eda(raw, clean))
        log.info("EDA figures saved to %s", config.FIGURES_DIR)

    # 4. Split ----------------------------------------------------------------
    X, y = split_features_target(clean)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.RANDOM_STATE
    )
    log.info("Train: %d rows | Test: %d rows", len(X_train), len(X_test))

    # 5. Tune -----------------------------------------------------------------
    baseline = baseline_score(X_train, y_train)
    log.info("Baseline (majority class) CV accuracy: %.4f", baseline)
    log.info("Running grid search (%s grid)...", "quick" if args.quick else "full")
    search = tune_model(X_train, y_train, quick=args.quick)
    summary = summarize_search(search)
    print("\nModel comparison (cross-validated on training data):")
    print(summary[["model", "cv_accuracy", "cv_std"]].round(4).to_string(index=False))
    best_params = {k: v for k, v in search.best_params_.items() if k != "classifier"}
    log.info("Best model: %s | CV accuracy %.4f",
             type(search.best_params_["classifier"]).__name__, search.best_score_)

    # 6. Evaluate -------------------------------------------------------------
    model = search.best_estimator_
    metrics = evaluate_model(model, X_test, y_test)
    features = top_features(model)
    plot_top_features(features)
    features.to_csv(config.REPORTS_DIR / "top_features.csv", index=False)
    save_report(metrics, summary, baseline, best_params)

    print("\nHeld-out test results:")
    for name in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
        print(f"  {name:<10} {metrics[name]:.4f}")
    print("\n" + metrics["classification_report"])

    # 7. Save & score new books ----------------------------------------------
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, config.MODEL_PATH)
    log.info("Model saved to %s", config.MODEL_PATH)

    if config.NEW_BOOKS_PATH.exists():
        scored = predict_popularity(load_raw_data(config.NEW_BOOKS_PATH), model)
        out_path = config.REPORTS_DIR / "new_book_predictions.csv"
        scored.to_csv(out_path, index=False)
        log.info("Scored %d new books -> %s", len(scored), out_path)

    log.info("Done in %.1f s", time.time() - start)


if __name__ == "__main__":
    main()
