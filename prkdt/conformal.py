"""Split conformal prediction for PRKDT classifiers and regressors.

Classification
--------------
- ``threshold`` — nonconformity ``1 - p̂(y)``; prediction sets are
  ``{y : p̂(y) ≥ 1 - q}`` (also yields a simple calibrated confidence).
- ``aps`` — Adaptive Prediction Sets (Romano et al.): cumulative soft-max
  style score over ranked class probabilities.

Regression
----------
- Absolute residual scores ``|y - ŷ|`` with symmetric intervals
  ``ŷ ± q``.

All methods are *split* (inductive) conformal: a held-out calibration fold
estimates the quantile. Finite-sample marginal coverage is ≈ ``1 - α``
under exchangeability.
"""

from __future__ import annotations

from typing import Literal, Optional, Tuple

import numpy as np

ConformalClassMethod = Literal["threshold", "aps"]


def _check_alpha(alpha: float) -> float:
    alpha = float(alpha)
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    return alpha


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample conformal quantile (ascending, with +1 correction)."""
    alpha = _check_alpha(alpha)
    scores = np.asarray(scores, dtype=float).ravel()
    n = len(scores)
    if n == 0:
        return 0.0
    # level = ceil((n+1)(1-α)) / n  →  qhat = quantile at that order index
    level = np.ceil((n + 1) * (1.0 - alpha)) / n
    level = min(level, 1.0)
    return float(np.quantile(scores, level, method="higher"))


def aps_nonconformity(proba: np.ndarray, y_enc: np.ndarray, random_state: Optional[int] = None) -> np.ndarray:
    """APS scores for labeled rows (randomized tie-break within the true class mass)."""
    proba = np.asarray(proba, dtype=float)
    y_enc = np.asarray(y_enc, dtype=int)
    rng = np.random.default_rng(random_state)
    n, k = proba.shape
    scores = np.empty(n, dtype=float)
    for i in range(n):
        order = np.argsort(-proba[i])  # descending probability
        cumsum = np.cumsum(proba[i, order])
        # position of true label in ranking
        rank = int(np.where(order == y_enc[i])[0][0])
        # randomized APS: score = cumsum up to true class, minus U * p_true
        u = float(rng.uniform())
        prev = 0.0 if rank == 0 else float(cumsum[rank - 1])
        scores[i] = prev + u * float(proba[i, y_enc[i]])
    return scores


def threshold_nonconformity(proba: np.ndarray, y_enc: np.ndarray) -> np.ndarray:
    proba = np.asarray(proba, dtype=float)
    y_enc = np.asarray(y_enc, dtype=int)
    return 1.0 - proba[np.arange(len(y_enc)), y_enc]


def aps_prediction_sets(
    proba: np.ndarray, qhat: float, random_state: Optional[int] = None
) -> list[np.ndarray]:
    """Build APS prediction sets given calibration quantile ``qhat``."""
    proba = np.asarray(proba, dtype=float)
    rng = np.random.default_rng(random_state)
    sets: list[np.ndarray] = []
    for i in range(len(proba)):
        order = np.argsort(-proba[i])
        cumsum = np.cumsum(proba[i, order])
        included = []
        for j, cidx in enumerate(order):
            prev = 0.0 if j == 0 else float(cumsum[j - 1])
            u = float(rng.uniform())
            score = prev + u * float(proba[i, cidx])
            if score <= qhat + 1e-12:
                included.append(int(cidx))
            else:
                # always include at least the top class if empty
                break
        if not included:
            included = [int(order[0])]
        sets.append(np.asarray(included, dtype=int))
    return sets


def threshold_prediction_sets(proba: np.ndarray, qhat: float) -> list[np.ndarray]:
    """Classes with ``1 - p̂(y) ≤ qhat`` i.e. ``p̂(y) ≥ 1 - qhat``."""
    proba = np.asarray(proba, dtype=float)
    thresh = 1.0 - qhat
    sets: list[np.ndarray] = []
    for i in range(len(proba)):
        idxs = np.where(proba[i] >= thresh - 1e-12)[0]
        if idxs.size == 0:
            idxs = np.asarray([int(np.argmax(proba[i]))], dtype=int)
        sets.append(idxs.astype(int))
    return sets


def calibrate_proba_threshold(proba: np.ndarray, qhat: float) -> np.ndarray:
    """Map leaf probabilities to conformal-aware confidences.

    Softmax-renormalize after clipping classes below the conformal threshold
    toward zero, then re-normalize. Classes that survive the set get mass
    proportional to ``p̂``; discarded classes get ε then renormalize.
    """
    proba = np.asarray(proba, dtype=float)
    thresh = max(1.0 - qhat, 0.0)
    out = proba.copy()
    for i in range(len(out)):
        mask = out[i] >= thresh - 1e-12
        if not mask.any():
            mask[int(np.argmax(out[i]))] = True
        clipped = np.where(mask, out[i], 0.0)
        s = clipped.sum()
        if s <= 0:
            clipped = out[i]
            s = clipped.sum()
        out[i] = clipped / s
    return out


class SplitConformalClassifierState:
    """Fitted split-conformal state for a classifier."""

    def __init__(
        self,
        method: ConformalClassMethod = "aps",
        alpha: float = 0.1,
        random_state: Optional[int] = None,
    ):
        self.method = method
        self.alpha = _check_alpha(alpha)
        self.random_state = random_state
        self.qhat_: Optional[float] = None
        self.n_calib_: int = 0

    def fit(self, proba_calib: np.ndarray, y_enc_calib: np.ndarray) -> "SplitConformalClassifierState":
        if self.method == "aps":
            scores = aps_nonconformity(proba_calib, y_enc_calib, random_state=self.random_state)
        elif self.method == "threshold":
            scores = threshold_nonconformity(proba_calib, y_enc_calib)
        else:
            raise ValueError(f"Unknown conformal method: {self.method}")
        self.qhat_ = conformal_quantile(scores, self.alpha)
        self.n_calib_ = len(y_enc_calib)
        return self

    def predict_set_indices(self, proba: np.ndarray) -> list[np.ndarray]:
        if self.qhat_ is None:
            raise RuntimeError("conformal state is not fit")
        if self.method == "aps":
            return aps_prediction_sets(proba, self.qhat_, random_state=self.random_state)
        return threshold_prediction_sets(proba, self.qhat_)

    def calibrate_proba(self, proba: np.ndarray) -> np.ndarray:
        if self.qhat_ is None:
            raise RuntimeError("conformal state is not fit")
        # Threshold-style renormalization works for both; APS sets are discrete
        # but calibrated proba still uses the survival threshold interpretation.
        return calibrate_proba_threshold(proba, self.qhat_)


class SplitConformalRegressorState:
    """Fitted split-conformal intervals for a regressor."""

    def __init__(self, alpha: float = 0.1):
        self.alpha = _check_alpha(alpha)
        self.qhat_: Optional[float] = None
        self.n_calib_: int = 0

    def fit(self, y_true: np.ndarray, y_pred: np.ndarray) -> "SplitConformalRegressorState":
        scores = np.abs(np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float))
        self.qhat_ = conformal_quantile(scores, self.alpha)
        self.n_calib_ = len(scores)
        return self

    def predict_interval(self, y_pred: np.ndarray) -> np.ndarray:
        if self.qhat_ is None:
            raise RuntimeError("conformal state is not fit")
        y_pred = np.asarray(y_pred, dtype=float).ravel()
        lo = y_pred - self.qhat_
        hi = y_pred + self.qhat_
        return np.column_stack([lo, hi])
