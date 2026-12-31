from typing import Dict, Tuple
import numpy as np
from scipy.optimize import minimize


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits / max(temperature, 1e-4)
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def compute_nll(logits: np.ndarray, labels: np.ndarray, temperature: float = 1.0) -> float:
    probs = softmax(logits, temperature=temperature)
    p_true = np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1.0)
    return float(-np.mean(np.log(p_true)))


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> Tuple[float, Dict]:
    confidences = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    accuracies = (preds == labels).astype(np.float64)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_stats = []
    N = len(labels)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        if b == n_bins - 1:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)
        count = int(mask.sum())
        if count > 0:
            avg_conf = float(np.mean(confidences[mask]))
            avg_acc = float(np.mean(accuracies[mask]))
            ece += (count / N) * abs(avg_acc - avg_conf)
        else:
            avg_conf = 0.0
            avg_acc = 0.0
        bin_stats.append(
            {
                "bin_low": round(float(lo), 3),
                "bin_high": round(float(hi), 3),
                "count": count,
                "avg_confidence": round(avg_conf, 4),
                "avg_accuracy": round(avg_acc, 4),
            }
        )
    return float(ece), {"bins": bin_stats}


def predictive_entropy(probs: np.ndarray) -> np.ndarray:
    p = np.clip(probs, 1e-12, 1.0)
    return -np.sum(p * np.log(p), axis=1)


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    """Fit scalar temperature T > 0 on validation set to minimize NLL."""
    res = minimize(
        lambda t: compute_nll(val_logits, val_labels, temperature=float(t[0])),
        x0=[1.2],
        bounds=[(0.2, 10.0)],
        method="L-BFGS-B",
    )
    return float(res.x[0])


def evaluate_calibration(
    val_logits: np.ndarray,
    val_labels: np.ndarray,
    test_logits: np.ndarray,
    test_labels: np.ndarray,
) -> Dict:
    temp = fit_temperature(val_logits, val_labels)

    probs_before = softmax(test_logits, temperature=1.0)
    probs_after = softmax(test_logits, temperature=temp)

    ece_before, bins_before = compute_ece(probs_before, test_labels)
    ece_after, bins_after = compute_ece(probs_after, test_labels)

    nll_before = compute_nll(test_logits, test_labels, temperature=1.0)
    nll_after = compute_nll(test_logits, test_labels, temperature=temp)

    ent_before = predictive_entropy(probs_before)
    ent_after = predictive_entropy(probs_after)

    return {
        "temperature": round(temp, 4),
        "before": {
            "ece": round(ece_before, 4),
            "nll": round(nll_before, 4),
            "mean_entropy": round(float(np.mean(ent_before)), 4),
            "bins": bins_before["bins"],
        },
        "after": {
            "ece": round(ece_after, 4),
            "nll": round(nll_after, 4),
            "mean_entropy": round(float(np.mean(ent_after)), 4),
            "bins": bins_after["bins"],
        },
    }

