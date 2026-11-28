"""Stage 7 - open-set check: decides when a prediction must be reported as UNKNOWN.

Two independent tests, either of which gives UNKNOWN:

1. Confidence : temperature-scaled max softmax below ``conf_threshold``.
2. Distance   : Mahalanobis distance from the feature vector to the nearest class centre
                (one shared covariance matrix) above ``dist_threshold``.

Everything is fitted on KNOWN data only (train features, validation logits). The held-out
UNKNOWN images are used for evaluation only (ml/training/calibrate_openset.py).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Single scalar T that minimises validation NLL of softmax(logits / T)."""
    z = torch.tensor(logits, dtype=torch.float64)
    y = torch.tensor(labels, dtype=torch.long)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(z / log_t.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp())


def softmax_conf(logits: np.ndarray, temperature: float) -> tuple[np.ndarray, np.ndarray]:
    z = logits.astype(np.float64) / temperature
    z -= z.max(axis=1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=1, keepdims=True)
    return p.argmax(1), p.max(1)


@dataclass
class OpenSetChecker:
    classes: list[str]
    temperature: float
    conf_threshold: float
    dist_threshold: float
    means: np.ndarray        # (C, D) class centres
    precision: np.ndarray    # (D, D) inverse of the shared covariance

    # ---------------------------------------------------------------- fitting
    @staticmethod
    def fit_gaussian(feats: np.ndarray, labels: np.ndarray, n_classes: int,
                     shrinkage: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
        f = feats.astype(np.float64)
        means = np.stack([f[labels == c].mean(0) for c in range(n_classes)])
        centred = f - means[labels]
        cov = centred.T @ centred / len(f)
        # Shrink towards a scaled identity so the inverse is stable.
        cov = (1 - shrinkage) * cov + shrinkage * np.trace(cov) / cov.shape[0] * np.eye(cov.shape[0])
        return means, np.linalg.inv(cov)

    # ---------------------------------------------------------------- scoring
    def distance(self, feats: np.ndarray) -> np.ndarray:
        """Mahalanobis distance to the nearest class centre."""
        f = feats.astype(np.float64)
        d = np.stack([np.einsum("nd,de,ne->n", f - m, self.precision, f - m) for m in self.means], axis=1)
        return np.sqrt(d.min(1).clip(min=0))

    def check(self, logits: np.ndarray, feats: np.ndarray) -> dict[str, np.ndarray]:
        pred, conf = softmax_conf(logits, self.temperature)
        dist = self.distance(feats)
        low_conf, far = conf < self.conf_threshold, dist > self.dist_threshold
        return {"pred": pred, "confidence": conf, "distance": dist,
                "low_confidence": low_conf, "far_from_classes": far, "unknown": low_conf | far}

    # ---------------------------------------------------------------- storage
    def save(self, path: Path) -> None:
        torch.save({"classes": self.classes, "temperature": self.temperature,
                    "conf_threshold": self.conf_threshold, "dist_threshold": self.dist_threshold,
                    "means": torch.tensor(self.means, dtype=torch.float32),
                    "precision": torch.tensor(self.precision, dtype=torch.float32)}, path)

    @classmethod
    def load(cls, path: Path) -> "OpenSetChecker":
        d = torch.load(path, map_location="cpu", weights_only=True)
        return cls(d["classes"], d["temperature"], d["conf_threshold"], d["dist_threshold"],
                   d["means"].numpy(), d["precision"].numpy())
