"""Step 3 — Feature extraction and binary anomaly classifier.

Changes from v2:
- Single patient-level split replaced with 5-fold StratifiedGroupKFold CV
- Each slice appears in exactly one test fold (no leakage, no waste)
- Reports mean ± std for all metrics across folds
- Per-fold ROC curves + mean curve plotted for both models
- Uncertainty scatter covers the full dataset (all folds combined)

Usage:
    python scripts/train_classifier.py
    python scripts/train_classifier.py --labels data/processed/preprocessed/labels.csv \
        --out-dir outputs --n-splits 5
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from utils import extract_features

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LOGGER = logging.getLogger(__name__)
np.random.seed(42)

# -----------------------------------------------------------------
# Feature names
# -----------------------------------------------------------------
_GLOBAL_FEATURE_NAMES = (
    ["mean", "std", "min", "max", "p25", "p75", "p50"]
    + ["mask_mean", "mask_std", "mask_area"]
    + [f"hist_{i}" for i in range(10)]
)
_PATCH_FEATURE_NAMES = [
    f"patch_{r}{c}_{stat}"
    for r in range(4)
    for c in range(4)
    for stat in ("mean", "std", "max")
]
FEATURE_NAMES = _GLOBAL_FEATURE_NAMES + _PATCH_FEATURE_NAMES  # 20 + 48 = 68


# -----------------------------------------------------------------
# Spatial feature extraction
# -----------------------------------------------------------------
def extract_spatial_features(array: np.ndarray, grid: int = 4) -> np.ndarray:
    """Extract per-patch statistics from a grid subdivision of the slice.

    Divides the 2-D array into (grid x grid) non-overlapping patches and
    computes mean, std, and max for each patch.

    Args:
        array: 2-D float array (256x256 after preprocessing).
        grid: Number of divisions along each axis (default 4 → 16 patches).

    Returns:
        1-D float32 array of length grid*grid*3.
    """
    h, w = array.shape
    ph, pw = h // grid, w // grid
    features = []
    for r in range(grid):
        for c in range(grid):
            patch = array[r * ph:(r + 1) * ph, c * pw:(c + 1) * pw]
            features.extend([patch.mean(), patch.std(), patch.max()])
    return np.array(features, dtype=np.float32)


# -----------------------------------------------------------------
# Feature matrix builder
# -----------------------------------------------------------------
def build_feature_matrix(labels_df: pd.DataFrame) -> tuple:
    """Load preprocessed arrays and build the feature matrix X and label vector y.

    Combines global statistics (20 features) with 4x4 spatial patch features
    (48 features) for a total of 68 features per slice.

    Args:
        labels_df: DataFrame with columns 'preprocessed_array', 'mask_array', 'label'.

    Returns:
        Tuple (X, y, valid_df):
          X        — float32 ndarray of shape (n_valid, 68)
          y        — int ndarray of shape (n_valid,)
          valid_df — subset of labels_df for successfully loaded rows
    """
    rows_X, rows_y, valid_rows = [], [], []

    for _, row in labels_df.iterrows():
        prep_path = Path(row["preprocessed_array"])
        mask_path = Path(row["mask_array"])

        if not prep_path.exists() or not mask_path.exists():
            LOGGER.warning("Missing array at '%s', skipping.", prep_path)
            continue

        preprocessed = np.load(str(prep_path))
        mask = np.load(str(mask_path)).astype(bool)

        global_feats = extract_features(preprocessed, mask)
        spatial_feats = extract_spatial_features(preprocessed, grid=4)
        rows_X.append(np.concatenate([global_feats, spatial_feats]))
        rows_y.append(int(row["label"]))
        valid_rows.append(row)

    X = np.array(rows_X, dtype=np.float32)
    y = np.array(rows_y, dtype=int)
    valid_df = pd.DataFrame(valid_rows).reset_index(drop=True)
    return X, y, valid_df


# -----------------------------------------------------------------
# Uncertainty estimation
# -----------------------------------------------------------------
def compute_uncertainty(clf: RandomForestClassifier, X_test: np.ndarray) -> tuple:
    """Estimate per-slice prediction uncertainty from individual RF trees.

    Args:
        clf: Fitted RandomForestClassifier.
        X_test: Feature matrix for the test set.

    Returns:
        Tuple (mean_probs, std_probs):
          mean_probs — mean anomaly probability across trees (shape: n_samples)
          std_probs  — std of anomaly probability across trees (shape: n_samples)
    """
    tree_probs = np.array([
        tree.predict_proba(X_test)[:, 1]
        for tree in clf.estimators_
    ])  # shape: (n_trees, n_samples)
    return tree_probs.mean(axis=0), tree_probs.std(axis=0)


# -----------------------------------------------------------------
# Optimal F1 threshold
# -----------------------------------------------------------------
def best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> tuple:
    """Find the probability threshold that maximises F1 on the given set.

    Args:
        y_true: True binary labels.
        y_prob: Predicted anomaly probabilities.

    Returns:
        Tuple (best_threshold, best_f1).
    """
    thresholds = np.linspace(0.01, 0.99, 199)
    best_t, best_f = 0.5, 0.0
    for t in thresholds:
        f = f1_score(y_true, (y_prob >= t).astype(int), zero_division=0)
        if f > best_f:
            best_f, best_t = f, t
    return best_t, best_f


# -----------------------------------------------------------------
# Summary table
# -----------------------------------------------------------------
def print_cv_summary(rf_folds: list, lr_folds: list) -> None:
    """Print a formatted mean ± std summary table for both models.

    Args:
        rf_folds: List of per-fold metric dicts for RandomForest.
        lr_folds: List of per-fold metric dicts for LogisticRegression.
    """
    keys = ["roc_auc", "average_precision", "f1_at_half", "f1_at_best"]
    headers = ["ROC-AUC", "Avg Precision", "F1@0.5", "F1@best"]

    lines = [
        f"{'Model':<22}" + "".join(f"{h:<17}" for h in headers),
        "-" * (22 + 17 * len(headers)),
    ]
    for name, folds in [("RandomForest", rf_folds), ("LogisticRegression", lr_folds)]:
        parts = []
        for k in keys:
            vals = [f[k] for f in folds]
            parts.append(f"{np.mean(vals):.3f} ± {np.std(vals):.3f}")
        lines.append(f"{name:<22}" + "".join(f"{p:<17}" for p in parts))

    summary = "\n".join(lines)
    LOGGER.info("Cross-validation results:\n%s", summary)
    print("\n" + summary + "\n")


# -----------------------------------------------------------------
# Plot helpers
# -----------------------------------------------------------------
def plot_cv_roc_curves(
    fold_data_rf: list,
    fold_data_lr: list,
    out_path: Path,
) -> None:
    """Save per-fold ROC curves with mean curves for both models.

    Each fold is drawn as a faint line; the interpolated mean is drawn bold.

    Args:
        fold_data_rf: List of (fpr, tpr, auc) tuples — one per fold, RF.
        fold_data_lr: List of (fpr, tpr, auc) tuples — one per fold, LR.
        out_path: Destination PNG path.
    """
    mean_fpr = np.linspace(0, 1, 100)
    fig, ax = plt.subplots(figsize=(7, 6))

    for model_folds, colour, label_prefix in [
        (fold_data_rf, "steelblue", "RF"),
        (fold_data_lr, "tomato", "LR"),
    ]:
        interp_tprs = []
        aucs = []
        for i, (fpr, tpr, auc) in enumerate(model_folds):
            ax.plot(fpr, tpr, color=colour, alpha=0.20, lw=1)
            interp_tprs.append(np.interp(mean_fpr, fpr, tpr))
            aucs.append(auc)

        mean_tpr = np.mean(interp_tprs, axis=0)
        mean_tpr[0], mean_tpr[-1] = 0.0, 1.0
        mean_auc = np.mean(aucs)
        std_auc = np.std(aucs)
        ax.plot(
            mean_fpr, mean_tpr,
            color=colour, lw=2.5,
            label=f"{label_prefix} mean (AUC={mean_auc:.3f}±{std_auc:.3f})",
        )

    ax.plot([0, 1], [0, 1], "k:", lw=1, label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("5-Fold CV ROC Curves")
    ax.legend(loc="lower right", fontsize=9)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=120, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("CV ROC curves saved to '%s'.", out_path)


def plot_confusion_matrix(cm: np.ndarray, title: str, out_path: Path) -> None:
    """Save a confusion matrix heatmap.

    Args:
        cm: 2x2 confusion matrix array.
        title: Figure title.
        out_path: Destination PNG path.
    """
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Normal", "Anomalous"],
        yticklabels=["Normal", "Anomalous"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=120, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("Confusion matrix saved to '%s'.", out_path)


def plot_feature_importances(
    importances: np.ndarray,
    feature_names: list,
    out_path: Path,
    top_n: int = 20,
) -> None:
    """Save a horizontal bar chart of the top-N mean feature importances across folds.

    Args:
        importances: Mean importance scores across CV folds.
        feature_names: Human-readable names aligned to importances.
        out_path: Destination PNG path.
        top_n: How many top features to show.
    """
    idx = np.argsort(importances)[-top_n:]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(range(len(idx)), importances[idx], align="center")
    ax.set_yticks(range(len(idx)))
    ax.set_yticklabels([feature_names[i] for i in idx], fontsize=8)
    ax.set_xlabel("Mean decrease in impurity (avg across folds)")
    ax.set_title(f"Top {top_n} Feature Importances — RandomForest (CV mean)")
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=120, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("Feature importances saved to '%s'.", out_path)


def plot_uncertainty_scatter(
    mean_probs: np.ndarray,
    std_probs: np.ndarray,
    y_true: np.ndarray,
    uncertain_threshold: float,
    out_path: Path,
) -> None:
    """Scatter plot of mean predicted probability vs. uncertainty (std across trees).

    When called after cross-validation this covers the full dataset, since each
    slice appears in exactly one test fold.

    Args:
        mean_probs: Mean anomaly probability per slice.
        std_probs: Std of anomaly probability per slice.
        y_true: True labels (0 normal, 1 anomalous).
        uncertain_threshold: Std above which a slice is flagged as uncertain.
        out_path: Destination PNG path.
    """
    from matplotlib.lines import Line2D

    colours = ["steelblue" if lbl == 0 else "tomato" for lbl in y_true]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(mean_probs, std_probs, c=colours, alpha=0.6, edgecolors="none", s=40)
    ax.axhline(uncertain_threshold, color="orange", linestyle="--", lw=1.5)
    ax.axvline(0.5, color="gray", linestyle=":", lw=1)
    legend_elements = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="steelblue",
               markersize=9, label="Normal"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="tomato",
               markersize=9, label="Anomalous"),
        Line2D([0], [0], color="orange", linestyle="--", lw=1.5,
               label=f"Uncertain (std>{uncertain_threshold})"),
    ]
    ax.legend(handles=legend_elements, loc="upper right", fontsize=9)
    ax.set_xlabel("Mean predicted anomaly probability")
    ax.set_ylabel("Std across 100 trees (uncertainty)")
    ax.set_title("Prediction Uncertainty — Full Dataset (5-fold CV)")
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=120, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("Uncertainty scatter saved to '%s'.", out_path)


# -----------------------------------------------------------------
# Main training function
# -----------------------------------------------------------------
def train_and_evaluate(
    labels_csv: Path,
    out_dir: Path,
    n_splits: int = 5,
    n_estimators: int = 100,
    uncertain_threshold: float = 0.25,
) -> dict:
    """End-to-end CV training and evaluation pipeline.

    Uses StratifiedGroupKFold so patient groups are never split across train/test
    and the class ratio is approximately preserved in every fold.

    Args:
        labels_csv: Path to labels.csv from preprocess.py.
        out_dir: Root output directory for figures and results.json.
        n_splits: Number of CV folds.
        n_estimators: Number of trees in the RandomForest.
        uncertain_threshold: Std threshold for flagging uncertain predictions.

    Returns:
        Dictionary of CV metrics for both models.
    """
    labels_csv = Path(labels_csv)
    out_dir = Path(out_dir)
    figures_dir = out_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(str(labels_csv))
    LOGGER.info("Building feature matrix from %d slices...", len(df))

    X, y, valid_df = build_feature_matrix(df)
    label_counts = dict(zip(*np.unique(y, return_counts=True)))
    LOGGER.info("Feature matrix: %s  |  Labels: %s", X.shape, label_counts)

    if len(np.unique(y)) < 2:
        raise ValueError("Need at least two classes to train a classifier.")

    groups = valid_df["StudyInstanceUID"].values
    n_patients = len(np.unique(groups))
    LOGGER.info(
        "Running %d-fold StratifiedGroupKFold CV over %d patients.",
        n_splits, n_patients,
    )

    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)

    rf_folds: list = []
    lr_folds: list = []
    rf_roc_data: list = []
    lr_roc_data: list = []
    rf_importances_all: list = []
    cm_accumulated = np.zeros((2, 2), dtype=int)

    # Arrays to hold full-dataset uncertainty (each slice in exactly one test fold)
    all_mean_probs = np.empty(len(y))
    all_std_probs = np.empty(len(y))

    for fold_idx, (train_idx, test_idx) in enumerate(cv.split(X, y, groups)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        n_test_pts = len(np.unique(groups[test_idx]))
        LOGGER.info(
            "Fold %d — train: %d slices, test: %d slices (%d patients) | "
            "class dist: %s",
            fold_idx + 1,
            len(y_train),
            len(y_test),
            n_test_pts,
            dict(zip(*np.unique(y_test, return_counts=True))),
        )

        # ---- Random Forest ----
        rf = RandomForestClassifier(
            n_estimators=n_estimators,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
        rf.fit(X_train, y_train)

        rf_prob = rf.predict_proba(X_test)[:, 1]
        rf_pred = rf.predict(X_test)
        rf_auc = roc_auc_score(y_test, rf_prob)
        rf_ap = average_precision_score(y_test, rf_prob)
        rf_f1_half = f1_score(y_test, rf_pred, zero_division=0)
        _, rf_best_f1 = best_f1_threshold(y_test, rf_prob)
        rf_fpr, rf_tpr, _ = roc_curve(y_test, rf_prob)

        mean_p, std_p = compute_uncertainty(rf, X_test)
        all_mean_probs[test_idx] = mean_p
        all_std_probs[test_idx] = std_p
        n_unc = int((std_p > uncertain_threshold).sum())

        rf_folds.append({
            "roc_auc": float(rf_auc),
            "average_precision": float(rf_ap),
            "f1_at_half": float(rf_f1_half),
            "f1_at_best": float(rf_best_f1),
            "n_uncertain": n_unc,
            "pct_uncertain": round(100.0 * n_unc / len(y_test), 1),
        })
        rf_roc_data.append((rf_fpr, rf_tpr, rf_auc))
        rf_importances_all.append(rf.feature_importances_)
        cm_accumulated += confusion_matrix(y_test, rf_pred)

        LOGGER.info(
            "  RF  — AUC: %.4f  AP: %.4f  F1@0.5: %.4f  F1@best: %.4f  "
            "uncertain: %d/%.0f%%",
            rf_auc, rf_ap, rf_f1_half, rf_best_f1,
            n_unc, 100.0 * n_unc / len(y_test),
        )

        # ---- Logistic Regression ----
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        lr = LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=42
        )
        lr.fit(X_train_s, y_train)

        lr_prob = lr.predict_proba(X_test_s)[:, 1]
        lr_pred = lr.predict(X_test_s)
        lr_auc = roc_auc_score(y_test, lr_prob)
        lr_ap = average_precision_score(y_test, lr_prob)
        lr_f1_half = f1_score(y_test, lr_pred, zero_division=0)
        _, lr_best_f1 = best_f1_threshold(y_test, lr_prob)
        lr_fpr, lr_tpr, _ = roc_curve(y_test, lr_prob)

        lr_folds.append({
            "roc_auc": float(lr_auc),
            "average_precision": float(lr_ap),
            "f1_at_half": float(lr_f1_half),
            "f1_at_best": float(lr_best_f1),
        })
        lr_roc_data.append((lr_fpr, lr_tpr, lr_auc))

        LOGGER.info(
            "  LR  — AUC: %.4f  AP: %.4f  F1@0.5: %.4f  F1@best: %.4f",
            lr_auc, lr_ap, lr_f1_half, lr_best_f1,
        )

    # ---- Aggregate ----
    def _mean_std(folds, key):
        vals = [f[key] for f in folds]
        return round(float(np.mean(vals)), 4), round(float(np.std(vals)), 4)

    print_cv_summary(rf_folds, lr_folds)

    mean_importances = np.mean(rf_importances_all, axis=0)
    n_uncertain_total = sum(f["n_uncertain"] for f in rf_folds)
    pct_uncertain_total = round(100.0 * n_uncertain_total / len(y), 1)
    LOGGER.info(
        "Overall uncertain slices (std>%.2f): %d / %d (%.1f%%)",
        uncertain_threshold, n_uncertain_total, len(y), pct_uncertain_total,
    )

    # ---- Plots ----
    plot_cv_roc_curves(rf_roc_data, lr_roc_data, figures_dir / "roc_curve.png")
    plot_confusion_matrix(
        cm_accumulated,
        "Confusion Matrix — RF (accumulated, 5 folds)",
        figures_dir / "confusion_matrix.png",
    )
    plot_feature_importances(
        mean_importances, FEATURE_NAMES, figures_dir / "feature_importances.png"
    )
    plot_uncertainty_scatter(
        all_mean_probs, all_std_probs, y, uncertain_threshold,
        figures_dir / "uncertainty_scatter.png",
    )

    # ---- Results ----
    metrics = {
        "cv_folds": n_splits,
        "random_forest": {
            "roc_auc_mean": _mean_std(rf_folds, "roc_auc")[0],
            "roc_auc_std": _mean_std(rf_folds, "roc_auc")[1],
            "avg_precision_mean": _mean_std(rf_folds, "average_precision")[0],
            "avg_precision_std": _mean_std(rf_folds, "average_precision")[1],
            "f1_at_half_mean": _mean_std(rf_folds, "f1_at_half")[0],
            "f1_at_half_std": _mean_std(rf_folds, "f1_at_half")[1],
            "f1_at_best_mean": _mean_std(rf_folds, "f1_at_best")[0],
            "f1_at_best_std": _mean_std(rf_folds, "f1_at_best")[1],
            "per_fold": rf_folds,
        },
        "logistic_regression": {
            "roc_auc_mean": _mean_std(lr_folds, "roc_auc")[0],
            "roc_auc_std": _mean_std(lr_folds, "roc_auc")[1],
            "avg_precision_mean": _mean_std(lr_folds, "average_precision")[0],
            "avg_precision_std": _mean_std(lr_folds, "average_precision")[1],
            "f1_at_half_mean": _mean_std(lr_folds, "f1_at_half")[0],
            "f1_at_half_std": _mean_std(lr_folds, "f1_at_half")[1],
            "f1_at_best_mean": _mean_std(lr_folds, "f1_at_best")[0],
            "f1_at_best_std": _mean_std(lr_folds, "f1_at_best")[1],
            "per_fold": lr_folds,
        },
        "uncertainty": {
            "threshold": uncertain_threshold,
            "n_uncertain_total": n_uncertain_total,
            "pct_uncertain_total": pct_uncertain_total,
        },
        "dataset": {
            "n_slices": int(len(y)),
            "n_patients": int(n_patients),
            "n_features": int(X.shape[1]),
            "label_counts": {int(k): int(v) for k, v in label_counts.items()},
        },
        "feature_importances": {
            name: round(float(imp), 6)
            for name, imp in zip(FEATURE_NAMES, mean_importances)
        },
    }

    results_path = out_dir / "results.json"
    with open(str(results_path), "w") as fh:
        json.dump(metrics, fh, indent=2)
    LOGGER.info("Results saved to '%s'.", results_path)

    return metrics


# -----------------------------------------------------------------
# CLI
# -----------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed argument namespace.
    """
    parser = argparse.ArgumentParser(
        description="Step 3: Extract features and train anomaly classifier."
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=Path("data/processed/preprocessed/labels.csv"),
        help="Path to labels.csv from preprocess.py",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs"),
        help="Output directory for figures and results.json",
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=5,
        help="Number of CV folds (default: 5)",
    )
    parser.add_argument(
        "--n-estimators",
        type=int,
        default=100,
        help="Number of RandomForest trees (default: 100)",
    )
    parser.add_argument(
        "--uncertain-threshold",
        type=float,
        default=0.25,
        help="Std threshold for flagging uncertain predictions (default: 0.25)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        level=logging.INFO,
    )
    args = parse_args()
    train_and_evaluate(
        labels_csv=args.labels,
        out_dir=args.out_dir,
        n_splits=args.n_splits,
        n_estimators=args.n_estimators,
        uncertain_threshold=args.uncertain_threshold,
    )
