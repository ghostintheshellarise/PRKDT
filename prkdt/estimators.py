"""scikit-learn style PRKDT classifiers and regressors.

``PRKDTClassifier`` / ``PRKDTRegressor`` follow the estimator API:
``fit``, ``predict``, ``predict_proba`` (classifier), ``get_params`` /
``set_params``, and sklearn validation helpers.

Optional split conformal calibration (``conformal=True``) adds:
- classifier: ``predict_proba`` (calibrated), ``predict_set``
- regressor: ``predict_interval``
"""

from __future__ import annotations

from typing import List, Literal, Optional, Tuple

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.model_selection import train_test_split
from sklearn.utils.multiclass import unique_labels
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

from .conformal import (
    ConformalClassMethod,
    SplitConformalClassifierState,
    SplitConformalRegressorState,
)
from .backends import BackendName
from .kernel_map import KernelFeatureMap, KernelName, MethodName
from .tree import PartitionResistantKernelTree


def _as_feature_map(
    feature_map: Optional[KernelFeatureMap],
    *,
    n_components: int,
    kernel: KernelName,
    method: MethodName,
    gamma: Optional[float],
    landmark_strategy: str,
    n_thresholds: int,
    random_state: Optional[int],
    backend: BackendName = "auto",
) -> KernelFeatureMap:
    if feature_map is not None:
        return feature_map
    return KernelFeatureMap(
        method=method,
        n_components=n_components,
        kernel=kernel,
        gamma=gamma,
        landmark_strategy=landmark_strategy,  # type: ignore[arg-type]
        backend=backend,
        random_state=0 if random_state is None else int(random_state),
    )


class _PRKDTBase(BaseEstimator):
    """Shared construction / embedding logic for classifier and regressor."""

    def __init__(
        self,
        *,
        feature_map: Optional[KernelFeatureMap] = None,
        n_components: int = 32,
        kernel: KernelName = "rbf",
        method: MethodName = "nystrom",
        gamma: Optional[float] = None,
        landmark_strategy: Literal["uniform", "farthest"] = "farthest",
        n_thresholds: int = 16,
        max_depth: int = 4,
        min_samples_split: int = 8,
        min_samples_leaf: int = 4,
        reference_gain_weight: float = 0.0,
        conformal: bool = False,
        conformal_size: float = 0.2,
        alpha: float = 0.1,
        backend: BackendName = "auto",
        random_state: Optional[int] = None,
    ):
        self.feature_map = feature_map
        self.n_components = n_components
        self.kernel = kernel
        self.method = method
        self.gamma = gamma
        self.landmark_strategy = landmark_strategy
        self.n_thresholds = n_thresholds
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.reference_gain_weight = reference_gain_weight
        self.conformal = conformal
        self.conformal_size = conformal_size
        self.alpha = alpha
        self.backend = backend
        self.random_state = random_state

    def _ensure_map(self, X: np.ndarray) -> KernelFeatureMap:
        fmap = getattr(self, "feature_map_", None)
        if fmap is not None and fmap.candidate_grid_ is not None:
            return fmap
        fmap = _as_feature_map(
            self.feature_map,
            n_components=self.n_components,
            kernel=self.kernel,
            method=self.method,
            gamma=self.gamma,
            landmark_strategy=self.landmark_strategy,
            n_thresholds=self.n_thresholds,
            random_state=self.random_state,
            backend=self.backend,
        )
        if fmap.candidate_grid_ is None:
            fmap.fit(X, n_thresholds=self.n_thresholds)
        self.feature_map_ = fmap
        return fmap

    def _make_tree(self, task: str) -> PartitionResistantKernelTree:
        return PartitionResistantKernelTree(
            feature_map=self.feature_map_,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            task=task,
            reference_gain_weight=self.reference_gain_weight,
        )

    def _split_conformal(
        self, X: np.ndarray, y: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if not (0.0 < float(self.conformal_size) < 1.0):
            raise ValueError("conformal_size must be in (0, 1)")
        return train_test_split(
            X,
            y,
            test_size=self.conformal_size,
            random_state=self.random_state,
            stratify=y if self._estimator_type == "classifier" else None,
        )

    # sklearn estimator type tag helpers set on subclasses
    _estimator_type: str = "classifier"

    def __sklearn_tags__(self):  # sklearn >= 1.6
        tags = super().__sklearn_tags__()
        return tags


class PRKDTClassifier(ClassifierMixin, _PRKDTBase):
    """Partition-resistant kernel decision tree classifier (sklearn API).

    Parameters
    ----------
    feature_map :
        Optional pre-fit ``KernelFeatureMap``. If omitted, one is fit on ``X``.
    conformal :
        If True, hold out ``conformal_size`` of training data for split
        conformal calibration.
    conformal_method :
        ``\"aps\"`` (Adaptive Prediction Sets) or ``\"threshold\"``.
    alpha :
        Target miscoverage for conformal sets (coverage ≈ ``1 - alpha``).
    """

    _estimator_type = "classifier"

    def __init__(
        self,
        *,
        feature_map: Optional[KernelFeatureMap] = None,
        n_components: int = 32,
        kernel: KernelName = "rbf",
        method: MethodName = "nystrom",
        gamma: Optional[float] = None,
        landmark_strategy: Literal["uniform", "farthest"] = "farthest",
        n_thresholds: int = 16,
        max_depth: int = 4,
        min_samples_split: int = 8,
        min_samples_leaf: int = 4,
        reference_gain_weight: float = 0.0,
        conformal: bool = False,
        conformal_method: ConformalClassMethod = "aps",
        conformal_size: float = 0.2,
        alpha: float = 0.1,
        backend: BackendName = "auto",
        random_state: Optional[int] = None,
    ):
        super().__init__(
            feature_map=feature_map,
            n_components=n_components,
            kernel=kernel,
            method=method,
            gamma=gamma,
            landmark_strategy=landmark_strategy,
            n_thresholds=n_thresholds,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            reference_gain_weight=reference_gain_weight,
            conformal=conformal,
            conformal_size=conformal_size,
            alpha=alpha,
            backend=backend,
            random_state=random_state,
        )
        self.conformal_method = conformal_method

    def fit(self, X, y, X_ref=None, y_ref=None):
        X, y = check_X_y(X, y, dtype=float, multi_output=False, y_numeric=False)
        self.classes_ = unique_labels(y)
        self.n_features_in_ = X.shape[1]
        self.n_classes_ = len(self.classes_)

        fmap = self._ensure_map(X if X_ref is None else np.asarray(X_ref, dtype=float))

        X_fit, y_fit = X, y
        X_cal = y_cal = None
        if self.conformal:
            if len(np.unique(y)) < 2 or X.shape[0] < 10:
                raise ValueError("Need enough samples/classes for conformal split")
            try:
                X_fit, X_cal, y_fit, y_cal = self._split_conformal(X, y)
            except ValueError:
                # stratification can fail on tiny folds — fall back without stratify
                X_fit, X_cal, y_fit, y_cal = train_test_split(
                    X, y, test_size=self.conformal_size, random_state=self.random_state
                )

        self.tree_estimator_ = self._make_tree("classification")
        self.tree_estimator_.fit(X_fit, y_fit, X_ref=X_ref, y_ref=y_ref)
        # Align classes_ with tree (may include ref labels)
        self.classes_ = self.tree_estimator_.classes_
        self.n_classes_ = len(self.classes_)
        self.tree_ = self.tree_estimator_.tree_
        self.n_features_kernel_ = self.tree_estimator_.n_features_kernel_

        self.conformal_ = None
        if self.conformal and X_cal is not None:
            proba_cal = self._raw_predict_proba(X_cal)
            y_enc = np.searchsorted(self.classes_, y_cal)
            state = SplitConformalClassifierState(
                method=self.conformal_method,
                alpha=self.alpha,
                random_state=self.random_state,
            )
            state.fit(proba_cal, y_enc)
            self.conformal_ = state
        return self

    def fit_phi(self, Phi, y, Phi_ref=None, y_ref=None):
        """Fit on a precomputed kernel embedding (vertical FL)."""
        Phi = check_array(Phi, dtype=float)
        y = np.asarray(y)
        if self.feature_map is None or self.feature_map.candidate_grid_ is None:
            raise RuntimeError("fit_phi requires a pre-fit feature_map with candidate_grid_")
        self.feature_map_ = self.feature_map
        self.n_features_in_ = Phi.shape[1]  # kernel dims when calling fit_phi directly
        self.classes_ = unique_labels(y)

        Phi_fit, y_fit = Phi, y
        Phi_cal = y_cal = None
        if self.conformal:
            Phi_fit, Phi_cal, y_fit, y_cal = train_test_split(
                Phi, y, test_size=self.conformal_size, random_state=self.random_state
            )

        self.tree_estimator_ = self._make_tree("classification")
        self.tree_estimator_.fit_phi(Phi_fit, y_fit, Phi_ref=Phi_ref, y_ref=y_ref)
        self.classes_ = self.tree_estimator_.classes_
        self.n_classes_ = len(self.classes_)
        self.tree_ = self.tree_estimator_.tree_
        self.n_features_kernel_ = self.tree_estimator_.n_features_kernel_

        self.conformal_ = None
        if self.conformal and Phi_cal is not None:
            proba_cal = self._raw_predict_proba_phi(Phi_cal)
            y_enc = np.searchsorted(self.classes_, y_cal)
            state = SplitConformalClassifierState(
                method=self.conformal_method,
                alpha=self.alpha,
                random_state=self.random_state,
            )
            state.fit(proba_cal, y_enc)
            self.conformal_ = state
        return self

    def _leaf_value(self, row: np.ndarray) -> np.ndarray:
        node = self.tree_
        assert node is not None
        while not node.is_leaf:
            assert node.feature is not None and node.threshold is not None
            node = node.left if row[node.feature] <= node.threshold else node.right
            assert node is not None
        assert node.value is not None
        return node.value.astype(float)

    def _raw_predict_proba_phi(self, Phi: np.ndarray) -> np.ndarray:
        Phi = np.asarray(Phi, dtype=float)
        k = len(self.classes_)
        out = np.zeros((len(Phi), k), dtype=float)
        for i, row in enumerate(Phi):
            counts = self._leaf_value(row)
            if counts.shape[0] < k:
                padded = np.zeros(k, dtype=float)
                padded[: counts.shape[0]] = counts
                counts = padded
            s = counts.sum()
            out[i] = counts / s if s > 0 else np.full(k, 1.0 / k)
        return out

    def _raw_predict_proba(self, X: np.ndarray) -> np.ndarray:
        Phi = self.feature_map_.transform(X)
        return self._raw_predict_proba_phi(Phi)

    def predict_proba(self, X):
        check_is_fitted(self, "tree_")
        X = check_array(X, dtype=float)
        proba = self._raw_predict_proba(X)
        if self.conformal_ is not None:
            return self.conformal_.calibrate_proba(proba)
        return proba

    def predict_proba_phi(self, Phi):
        check_is_fitted(self, "tree_")
        Phi = check_array(Phi, dtype=float)
        proba = self._raw_predict_proba_phi(Phi)
        if self.conformal_ is not None:
            return self.conformal_.calibrate_proba(proba)
        return proba

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]

    def predict_phi(self, Phi):
        proba = self.predict_proba_phi(Phi)
        return self.classes_[np.argmax(proba, axis=1)]

    def predict_set(self, X) -> List[np.ndarray]:
        """Conformal prediction sets (labels), requiring ``conformal=True`` at fit."""
        check_is_fitted(self, "tree_")
        if self.conformal_ is None:
            raise RuntimeError("predict_set requires conformal=True at fit time")
        X = check_array(X, dtype=float)
        proba = self._raw_predict_proba(X)
        idx_sets = self.conformal_.predict_set_indices(proba)
        return [self.classes_[s] for s in idx_sets]

    def score(self, X, y, sample_weight=None):
        return ClassifierMixin.score(self, X, y, sample_weight=sample_weight)


class PRKDTRegressor(RegressorMixin, _PRKDTBase):
    """Partition-resistant kernel decision tree regressor (sklearn API)."""

    _estimator_type = "regressor"

    def __init__(
        self,
        *,
        feature_map: Optional[KernelFeatureMap] = None,
        n_components: int = 32,
        kernel: KernelName = "rbf",
        method: MethodName = "nystrom",
        gamma: Optional[float] = None,
        landmark_strategy: Literal["uniform", "farthest"] = "farthest",
        n_thresholds: int = 16,
        max_depth: int = 4,
        min_samples_split: int = 8,
        min_samples_leaf: int = 4,
        reference_gain_weight: float = 0.0,
        conformal: bool = False,
        conformal_size: float = 0.2,
        alpha: float = 0.1,
        backend: BackendName = "auto",
        random_state: Optional[int] = None,
    ):
        super().__init__(
            feature_map=feature_map,
            n_components=n_components,
            kernel=kernel,
            method=method,
            gamma=gamma,
            landmark_strategy=landmark_strategy,
            n_thresholds=n_thresholds,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            reference_gain_weight=reference_gain_weight,
            conformal=conformal,
            conformal_size=conformal_size,
            alpha=alpha,
            backend=backend,
            random_state=random_state,
        )

    def fit(self, X, y, X_ref=None, y_ref=None):
        X, y = check_X_y(X, y, dtype=float, multi_output=False, y_numeric=True)
        y = np.asarray(y, dtype=float)
        self.n_features_in_ = X.shape[1]
        self._ensure_map(X if X_ref is None else np.asarray(X_ref, dtype=float))

        X_fit, y_fit = X, y
        X_cal = y_cal = None
        if self.conformal:
            X_fit, X_cal, y_fit, y_cal = train_test_split(
                X, y, test_size=self.conformal_size, random_state=self.random_state
            )

        self.tree_estimator_ = self._make_tree("regression")
        self.tree_estimator_.fit(X_fit, y_fit, X_ref=X_ref, y_ref=y_ref)
        self.tree_ = self.tree_estimator_.tree_
        self.n_features_kernel_ = self.tree_estimator_.n_features_kernel_

        self.conformal_ = None
        if self.conformal and X_cal is not None:
            y_hat = self.tree_estimator_.predict(X_cal)
            state = SplitConformalRegressorState(alpha=self.alpha)
            state.fit(y_cal, y_hat)
            self.conformal_ = state
        return self

    def predict(self, X):
        check_is_fitted(self, "tree_estimator_")
        X = check_array(X, dtype=float)
        return self.tree_estimator_.predict(X)

    def predict_interval(self, X) -> np.ndarray:
        """Conformal prediction intervals, shape ``(n_samples, 2)``."""
        check_is_fitted(self, "tree_estimator_")
        if self.conformal_ is None:
            raise RuntimeError("predict_interval requires conformal=True at fit time")
        X = check_array(X, dtype=float)
        y_hat = self.predict(X)
        return self.conformal_.predict_interval(y_hat)

    def score(self, X, y, sample_weight=None):
        return RegressorMixin.score(self, X, y, sample_weight=sample_weight)
