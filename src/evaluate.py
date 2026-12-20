"""
Model evaluation on the held-out test set.

Reports accuracy (the project's main metric) alongside precision, recall,
F1 and ROC-AUC, draws a confusion matrix and ROC curve, and lists the
features that push predictions most strongly toward each class.
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from src import config


def _scores(model: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """Continuous score for the positive class (probability if available, else margin)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def evaluate_model(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Compute test metrics and save the confusion matrix / ROC curve figures."""
    y_pred = model.predict(X_test)
    y_score = _scores(model, X_test)
    labels = [config.NEGATIVE_LABEL, config.POSITIVE_LABEL]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_score),
        "classification_report": classification_report(y_test, y_pred, target_names=labels),
        # Rows = actual [Unpopular, Popular], columns = predicted.
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }

    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, display_labels=labels, cmap="Blues", ax=ax)
    ax.set_title(f"Confusion matrix (accuracy = {metrics['accuracy']:.3f})")
    fig.savefig(config.FIGURES_DIR / "06_confusion_matrix.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4.5))
    RocCurveDisplay.from_predictions(y_test, y_score, ax=ax, name="Tuned model")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random guess")
    ax.legend(loc="lower right")
    ax.set_title("ROC curve (test set)")
    fig.savefig(config.FIGURES_DIR / "07_roc_curve.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    return metrics


def top_features(model: Pipeline, n: int = 15) -> pd.DataFrame:
    """Most influential features of the fitted pipeline.

    Linear models: signed coefficients (positive -> Popular, negative -> Unpopular).
    Tree models: impurity-based importances (always positive).
    """
    names = model.named_steps["preprocess"].get_feature_names_out()
    clf = model.named_steps["classifier"]

    if hasattr(clf, "coef_"):
        weights = clf.coef_.ravel()
        table = pd.DataFrame({"feature": names, "weight": weights})
        top_pos = table.nlargest(n, "weight").assign(direction=config.POSITIVE_LABEL)
        top_neg = table.nsmallest(n, "weight").assign(direction=config.NEGATIVE_LABEL)
        return pd.concat([top_pos, top_neg], ignore_index=True)

    if hasattr(clf, "feature_importances_"):
        table = pd.DataFrame({"feature": names, "weight": clf.feature_importances_})
        return table.nlargest(2 * n, "weight").assign(direction="importance").reset_index(drop=True)

    return pd.DataFrame(columns=["feature", "weight", "direction"])


def plot_top_features(table: pd.DataFrame) -> None:
    if table.empty:
        return
    ordered = table.sort_values("weight")
    colors = ordered["direction"].map({config.POSITIVE_LABEL: "seagreen",
                                       config.NEGATIVE_LABEL: "indianred"}).fillna("steelblue")
    fig, ax = plt.subplots(figsize=(8, max(4, 0.28 * len(ordered))))
    ax.barh(ordered["feature"], ordered["weight"], color=colors)
    ax.set_title("Most influential features")
    ax.set_xlabel("Weight")
    fig.savefig(config.FIGURES_DIR / "08_top_features.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def save_report(metrics: dict, search_summary: pd.DataFrame, baseline: float, best_params: dict) -> None:
    """Persist metrics (JSON), model comparison (CSV) and a readable text report."""
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    numeric_metrics = {k: round(float(v), 4) for k, v in metrics.items()
                       if k not in ("classification_report", "confusion_matrix")}
    numeric_metrics["baseline_cv_accuracy"] = round(float(baseline), 4)
    (config.REPORTS_DIR / "metrics.json").write_text(json.dumps(
        {**numeric_metrics, "confusion_matrix": metrics["confusion_matrix"]}, indent=2))

    search_summary.to_csv(config.REPORTS_DIR / "model_comparison.csv", index=False)

    lines = [
        "MODEL REPORT",
        "=" * 70,
        f"Baseline (majority class) CV accuracy: {baseline:.4f}",
        "",
        "Best cross-validated accuracy per model family:",
        search_summary[["model", "cv_accuracy", "cv_std"]].round(4).to_string(index=False),
        "",
        "Selected hyper-parameters:",
        *[f"  {k} = {v}" for k, v in best_params.items()],
        "",
        "Held-out test metrics:",
        *[f"  {k:<10} {v:.4f}" for k, v in numeric_metrics.items() if k != "baseline_cv_accuracy"],
        "",
        f"Confusion matrix (rows = actual, cols = predicted; Unpopular, Popular): {metrics['confusion_matrix']}",
        "",
        metrics["classification_report"],
    ]
    (config.REPORTS_DIR / "model_report.txt").write_text("\n".join(lines))
