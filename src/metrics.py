"""Clinical evaluation metrics: ECE, Youden's J threshold optimization, and DeLong ROC test."""

from typing import Any, Dict, List, Tuple

import numpy as np
import scipy.stats as stats
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) using uniform probability bins."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)

    ece = 0.0
    for idx, (bin_lower, bin_upper) in enumerate(zip(bin_boundaries[:-1], bin_boundaries[1:])):
        if idx == 0:
            in_bin = (y_prob >= bin_lower) & (y_prob <= bin_upper)
        else:
            in_bin = (y_prob > bin_lower) & (y_prob <= bin_upper)
        prop_in_bin = np.mean(in_bin)
        if prop_in_bin > 0:
            accuracy_in_bin = np.mean(y_true[in_bin])
            avg_confidence_in_bin = np.mean(y_prob[in_bin])
            ece += np.abs(accuracy_in_bin - avg_confidence_in_bin) * prop_in_bin

    return float(ece)


def find_optimal_threshold_youden(
    y_true: np.ndarray,
    probs: np.ndarray,
) -> Tuple[float, float, float, float]:
    """
    Compute the optimal classification threshold maximizing Youden's J statistic
    (Sensitivity + Specificity - 1), balancing early sepsis detection and alarm fatigue in the ICU.
    """
    fpr, tpr, thresholds = roc_curve(y_true, probs)
    j_scores = tpr - fpr
    best_idx = int(np.argmax(j_scores))
    best_threshold = float(thresholds[best_idx])

    preds = (probs >= best_threshold).astype(int)
    _, fp, fn, tp = confusion_matrix(y_true, preds).ravel()

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    return best_threshold, float(precision), float(recall), float(j_scores[best_idx])


def evaluate_predictions(
    model_name: str,
    y_true: np.ndarray,
    probs: np.ndarray,
) -> Dict[str, Any]:
    """Compute full ICU evaluation suite for a model's predicted probabilities."""
    auc = roc_auc_score(y_true, probs)
    ap = average_precision_score(y_true, probs)
    brier = brier_score_loss(y_true, probs)
    ece = compute_ece(y_true, probs)

    opt_thresh, precision, recall, youden_j = find_optimal_threshold_youden(y_true, probs)
    preds_binary = (probs >= opt_thresh).astype(int)
    _, fp, fn, _ = confusion_matrix(y_true, preds_binary).ravel()

    return {
        "Model": model_name,
        "ROC-AUC": round(float(auc), 4),
        "Avg Precision": round(float(ap), 4),
        "Brier Score": round(float(brier), 4),
        "ECE": round(float(ece), 4),
        "Youden Threshold": round(opt_thresh, 4),
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "Youden J": round(youden_j, 4),
        "False Positives": int(fp),
        "False Negatives": int(fn),
    }


def delong_roc_test(
    ground_truth: np.ndarray,
    predictions_dict: Dict[str, np.ndarray],
) -> List[Dict[str, Any]]:
    """
    Pairwise non-parametric DeLong test for comparing ROC-AUC across correlated models
    evaluated on the same test set.
    """
    y = np.asarray(ground_truth)
    m = int(np.sum(y == 1))
    n = int(np.sum(y == 0))

    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]

    model_names = list(predictions_dict.keys())
    k = len(model_names)

    v10 = np.zeros((m, k))
    v01 = np.zeros((n, k))
    aucs: List[float] = []

    for idx, name in enumerate(model_names):
        preds = np.asarray(predictions_dict[name])
        pos_preds = preds[pos_idx]
        neg_preds = preds[neg_idx]

        all_preds = np.concatenate([pos_preds, neg_preds])
        ranks = stats.rankdata(all_preds)
        pos_ranks = stats.rankdata(pos_preds)
        neg_ranks = stats.rankdata(neg_preds)

        v10[:, idx] = (ranks[:m] - pos_ranks) / n
        v01[:, idx] = (m - (ranks[m:] - neg_ranks)) / m
        aucs.append(float(np.mean(v10[:, idx])))

    s10 = np.cov(v10, rowvar=False) if k > 1 else np.var(v10, ddof=1)
    s01 = np.cov(v01, rowvar=False) if k > 1 else np.var(v01, ddof=1)
    cov_matrix = (1.0 / m) * s10 + (1.0 / n) * s01

    results: List[Dict[str, Any]] = []
    for i in range(k):
        for j in range(i + 1, k):
            auc_diff = aucs[i] - aucs[j]
            contrast = np.zeros(k)
            contrast[i] = 1.0
            contrast[j] = -1.0
            var_diff = float(contrast @ cov_matrix @ contrast)

            if var_diff <= 0:
                z_score = 0.0
                p_val = 1.0
            else:
                z_score = auc_diff / np.sqrt(var_diff)
                p_val = float(2.0 * (1.0 - stats.norm.cdf(np.abs(z_score))))

            results.append({
                "Comparison": f"{model_names[i]} vs {model_names[j]}",
                "AUC_1": round(aucs[i], 4),
                "AUC_2": round(aucs[j], 4),
                "AUC_Difference": round(auc_diff, 4),
                "Z_score": round(z_score, 4),
                "p_value": p_val,
            })

    return results
