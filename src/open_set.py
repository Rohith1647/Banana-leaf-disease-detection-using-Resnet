from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.stats import weibull_min
from sklearn.covariance import LedoitWolf
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def _softmax_np(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    z = logits / temp
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def _eucos_distance(x: np.ndarray, mav: np.ndarray, euc_weight: float = 0.05) -> float:
    """Combined Euclidean + Cosine distance used in OpenMax MAV distance calculation."""
    diff = x - mav
    euc = float(np.linalg.norm(diff))
    nx = float(np.linalg.norm(x)) + 1e-8
    nm = float(np.linalg.norm(mav)) + 1e-8
    cos_dist = 1.0 - float(np.dot(x, mav) / (nx * nm))
    return euc_weight * euc + cos_dist


class OpenMaxDetector:
    """
    OpenMax (Bendale & Boult, CVPR 2016) implemented with Mean Activation Vectors (MAV)
    and Weibull Extreme Value Theory (EVT) tail fitting via scipy.stats.weibull_min.
    """

    def __init__(self, num_classes: int, tail_ratio: float = 0.25, alpha_rank: int = 3, euc_weight: float = 0.15):
        self.num_classes = num_classes
        self.tail_ratio = tail_ratio
        self.alpha_rank = min(alpha_rank, num_classes)
        self.euc_weight = euc_weight
        self.mavs: Dict[int, np.ndarray] = {}
        self.weibull_params: Dict[int, Tuple[float, float, float]] = {}

    def fit(self, logits: np.ndarray, labels: np.ndarray):
        preds = np.argmax(logits, axis=1)
        for c in range(self.num_classes):
            mask = (labels == c) & (preds == c)
            if mask.sum() < 10:
                mask = labels == c
            cls_vecs = logits[mask]
            mav = np.mean(cls_vecs, axis=0)
            self.mavs[c] = mav

            dists = np.array([_eucos_distance(v, mav, self.euc_weight) for v in cls_vecs])
            dists_sorted = np.sort(dists)
            tail_size = max(8, min(25, int(round(self.tail_ratio * len(dists_sorted)))))
            tail = dists_sorted[-tail_size:]
            # Fit Weibull distribution on extreme tail distances
            try:
                shape, loc, scale = weibull_min.fit(tail, floc=0.0)
                if not np.isfinite(shape) or not np.isfinite(scale) or scale <= 1e-6:
                    raise ValueError("Degenerate Weibull fit")
            except Exception:
                shape, loc, scale = 2.0, 0.0, max(float(np.mean(tail)), 1e-3)
            self.weibull_params[c] = (float(shape), float(loc), float(scale))
        return self

    def predict_probs(self, logits: np.ndarray) -> np.ndarray:
        """
        Returns (N, num_classes + 1) OpenMax probability array where index num_classes is Unknown.
        """
        N = logits.shape[0]
        out = np.zeros((N, self.num_classes + 1), dtype=np.float64)

        for i in range(N):
            v = logits[i].astype(np.float64)
            # Shift activations positive so revision transfers positive mass to Unknown
            v_pos = v - np.min(v) + 0.1
            ranked = np.argsort(v_pos)[::-1]

            v_rev = v_pos.copy()
            v_unk = 0.0
            for rank_idx in range(self.alpha_rank):
                c = int(ranked[rank_idx])
                rank_weight = (self.alpha_rank - rank_idx) / float(self.alpha_rank)
                dist = _eucos_distance(v, self.mavs[c], self.euc_weight)
                shape, loc, scale = self.weibull_params[c]
                w_score = float(weibull_min.cdf(dist, shape, loc=loc, scale=scale))
                w_score = float(np.clip(w_score * rank_weight, 0.0, 1.0))

                v_unk += v_pos[c] * w_score
                v_rev[c] = v_pos[c] * (1.0 - w_score)

            full_vec = np.concatenate([v_rev, [v_unk]])
            full_vec = full_vec - np.max(full_vec)
            exp_v = np.exp(full_vec)
            out[i] = exp_v / np.sum(exp_v)

        return out

    def score_unknown(self, logits: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        probs = self.predict_probs(logits)
        known_preds = np.argmax(probs[:, : self.num_classes], axis=1)
        unknown_score = probs[:, self.num_classes]
        return known_preds, unknown_score

    def state_dict(self) -> Dict:
        return {
            "num_classes": self.num_classes,
            "tail_ratio": self.tail_ratio,
            "alpha_rank": self.alpha_rank,
            "euc_weight": self.euc_weight,
            "mavs": {str(k): v.tolist() for k, v in self.mavs.items()},
            "weibull_params": {str(k): list(v) for k, v in self.weibull_params.items()},
        }

    @classmethod
    def from_state_dict(cls, d: Dict) -> "OpenMaxDetector":
        obj = cls(
            num_classes=d["num_classes"],
            tail_ratio=d["tail_ratio"],
            alpha_rank=d["alpha_rank"],
            euc_weight=d["euc_weight"],
        )
        obj.mavs = {int(k): np.array(v, dtype=np.float64) for k, v in d["mavs"].items()}
        obj.weibull_params = {int(k): tuple(v) for k, v in d["weibull_params"].items()}
        return obj


class MahalanobisDetector:
    """Class-conditional Gaussian Mahalanobis distance OOD detector on 512-D features."""

    def __init__(self, num_classes: int):
        self.num_classes = num_classes
        self.means: Dict[int, np.ndarray] = {}
        self.precision: Optional[np.ndarray] = None

    def fit(self, features: np.ndarray, labels: np.ndarray):
        centered = []
        for c in range(self.num_classes):
            cls_f = features[labels == c]
            mu = np.mean(cls_f, axis=0)
            self.means[c] = mu
            centered.append(cls_f - mu)
        all_centered = np.vstack(centered)
        lw = LedoitWolf(assume_centered=True).fit(all_centered)
        self.precision = lw.precision_
        return self

    def score_unknown(self, features: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        dists = []
        for c in range(self.num_classes):
            diff = features - self.means[c]
            m = np.sum((diff @ self.precision) * diff, axis=1)
            dists.append(m)
        dists = np.stack(dists, axis=1)  # (N, K)
        known_preds = np.argmin(dists, axis=1)
        unknown_score = np.min(dists, axis=1)
        return known_preds, unknown_score

    def state_dict(self) -> Dict:
        return {
            "num_classes": self.num_classes,
            "means": {str(k): v.tolist() for k, v in self.means.items()},
            "precision": self.precision.tolist(),
        }

    @classmethod
    def from_state_dict(cls, d: Dict) -> "MahalanobisDetector":
        obj = cls(num_classes=d["num_classes"])
        obj.means = {int(k): np.array(v, dtype=np.float64) for k, v in d["means"].items()}
        obj.precision = np.array(d["precision"], dtype=np.float64)
        return obj


class PrototypeDetector:
    """Contrastive / Cosine Prototype-based Open-Set Recognition."""

    def __init__(self, num_classes: int):
        self.num_classes = num_classes
        self.prototypes: Optional[np.ndarray] = None  # (K, D) unit vectors

    def fit(self, feat_norm: np.ndarray, labels: np.ndarray):
        protos = []
        for c in range(self.num_classes):
            mu = np.mean(feat_norm[labels == c], axis=0)
            mu = mu / (np.linalg.norm(mu) + 1e-8)
            protos.append(mu)
        self.prototypes = np.stack(protos, axis=0)
        return self

    def score_unknown(self, feat_norm: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        cos_sim = feat_norm @ self.prototypes.T  # (N, K)
        known_preds = np.argmax(cos_sim, axis=1)
        max_sim = np.max(cos_sim, axis=1)
        unknown_score = 1.0 - max_sim
        return known_preds, unknown_score

    def state_dict(self) -> Dict:
        return {
            "num_classes": self.num_classes,
            "prototypes": self.prototypes.tolist(),
        }

    @classmethod
    def from_state_dict(cls, d: Dict) -> "PrototypeDetector":
        obj = cls(num_classes=d["num_classes"])
        obj.prototypes = np.array(d["prototypes"], dtype=np.float64)
        return obj


def msp_score_unknown(logits: np.ndarray, temp: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    probs = _softmax_np(logits, temp=temp)
    known_preds = np.argmax(probs, axis=1)
    unknown_score = 1.0 - np.max(probs, axis=1)
    return known_preds, unknown_score


def energy_score_unknown(logits: np.ndarray, temp: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    known_preds = np.argmax(logits, axis=1)
    z = logits / temp
    m = np.max(z, axis=1, keepdims=True)
    lse = m[:, 0] + np.log(np.sum(np.exp(z - m), axis=1))
    energy = -temp * lse  # Higher energy => more likely unknown
    return known_preds, energy


def compute_osr_metrics(
    known_preds: np.ndarray,
    unknown_scores: np.ndarray,
    true_known_labels: np.ndarray,
    true_is_unknown: np.ndarray,
    threshold: Optional[float] = None,
    val_known_scores: Optional[np.ndarray] = None,
) -> Dict:
    """
    Evaluate both closed-set known classification and open-set unknown detection.
    """
    known_mask = true_is_unknown == 0
    y_true_k = true_known_labels[known_mask]
    y_pred_k = known_preds[known_mask]

    closed_acc = float(accuracy_score(y_true_k, y_pred_k))
    closed_macro_f1 = float(f1_score(y_true_k, y_pred_k, average="macro", zero_division=0))
    closed_precision = float(precision_score(y_true_k, y_pred_k, average="macro", zero_division=0))
    closed_recall = float(recall_score(y_true_k, y_pred_k, average="macro", zero_division=0))

    # Unknown detection (1 = Unknown, 0 = Known)
    auroc = float(roc_auc_score(true_is_unknown, unknown_scores))
    aupr_unk = float(average_precision_score(true_is_unknown, unknown_scores))

    # Determine threshold: either 95th percentile of validation known scores (5% FPR target)
    # or Youden's J optimal operating point on test/val
    if threshold is None:
        if val_known_scores is not None:
            threshold = float(np.quantile(val_known_scores, 0.90))
        else:
            fpr, tpr, ths = roc_curve(true_is_unknown, unknown_scores)
            j_idx = int(np.argmax(tpr - fpr))
            threshold = float(ths[j_idx])

    pred_is_unknown = (unknown_scores >= threshold).astype(int)
    unknown_rejection_rate = float(np.mean(pred_is_unknown[true_is_unknown == 1] == 1))
    known_acceptance_rate = float(np.mean(pred_is_unknown[true_is_unknown == 0] == 0))
    balanced_detection_acc = 0.5 * (unknown_rejection_rate + known_acceptance_rate)

    # Full open-set (K+1)-class accuracy and Macro F1
    K = int(np.max(true_known_labels[known_mask])) + 1
    y_true_os = np.where(true_is_unknown == 1, K, true_known_labels)
    y_pred_os = np.where(pred_is_unknown == 1, K, known_preds)
    open_set_acc = float(accuracy_score(y_true_os, y_pred_os))
    open_set_macro_f1 = float(f1_score(y_true_os, y_pred_os, average="macro", zero_division=0))

    return {
        "closed_accuracy": round(closed_acc, 4),
        "closed_macro_f1": round(closed_macro_f1, 4),
        "closed_precision": round(closed_precision, 4),
        "closed_recall": round(closed_recall, 4),
        "auroc": round(auroc, 4),
        "aupr_unknown": round(aupr_unk, 4),
        "threshold": round(float(threshold), 4),
        "unknown_rejection_rate": round(unknown_rejection_rate, 4),
        "known_acceptance_rate": round(known_acceptance_rate, 4),
        "balanced_detection_accuracy": round(balanced_detection_acc, 4),
        "open_set_accuracy": round(open_set_acc, 4),
        "open_set_macro_f1": round(open_set_macro_f1, 4),
    }

