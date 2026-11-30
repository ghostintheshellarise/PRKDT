"""CART-style tree over a fixed kernel feature map + fixed candidate grid."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple

import numpy as np

from .kernel_map import KernelFeatureMap


@dataclass
class TreeNode:
    feature: Optional[int] = None
    threshold: Optional[float] = None
    left: Optional["TreeNode"] = None
    right: Optional["TreeNode"] = None
    value: Optional[np.ndarray] = None  # class distribution or mean
    n_samples: int = 0
    impurity: float = 0.0
    is_leaf: bool = False

    def to_dict(self) -> dict:
        d: dict[str, Any] = {
            "n_samples": self.n_samples,
            "impurity": float(self.impurity),
            "is_leaf": self.is_leaf,
        }
        if self.is_leaf:
            d["value"] = None if self.value is None else self.value.tolist()
        else:
            d["feature"] = self.feature
            d["threshold"] = float(self.threshold) if self.threshold is not None else None
            d["left"] = self.left.to_dict() if self.left else None
            d["right"] = self.right.to_dict() if self.right else None
        return d


def _gini(counts: np.ndarray) -> float:
    total = counts.sum()
    if total <= 0:
        return 0.0
    p = counts / total
    return float(1.0 - np.sum(p * p))


def _mse(y: np.ndarray) -> float:
    if y.size == 0:
        return 0.0
    return float(np.mean((y - y.mean()) ** 2))


@dataclass
class PartitionResistantKernelTree:
    """Hybrid decision tree: kernel embedding + fixed candidates + deterministic ties.

    Why this resists data partitions
    --------------------------------
    Vanilla CART proposes thresholds from midpoints of *local* sorted values.
    Different partitions ⇒ different candidates ⇒ different trees.

    This estimator:
    1. Embeds with a **shared** ``KernelFeatureMap`` (landmarks / RFF fixed).
    2. Only evaluates thresholds on the map's **fixed candidate grid**.
    3. Breaks impurity ties lexicographically by ``(feature_index, threshold)``.
    4. Optionally blends local gain with **reference-set gain** (``reference_gain_weight``)
       so partitions agree more on which split wins.

    Independent partitions still need not be bit-identical unless
    ``reference_gain_weight=1`` and the reference region masks stay aligned.
    For exact identity, use ``AnchoredKernelTree`` or ``ConsensusKernelTree``.
    """

    feature_map: KernelFeatureMap
    max_depth: int = 4
    min_samples_split: int = 8
    min_samples_leaf: int = 4
    task: str = "classification"  # or "regression"
    reference_gain_weight: float = 0.0  # 0 = local only; 1 = reference only
    classes_: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    tree_: Optional[TreeNode] = field(default=None, init=False, repr=False)
    n_features_kernel_: Optional[int] = field(default=None, init=False, repr=False)
    _Phi_ref: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    _y_ref: Optional[np.ndarray] = field(default=None, init=False, repr=False)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_ref: Optional[np.ndarray] = None,
        y_ref: Optional[np.ndarray] = None,
    ) -> "PartitionResistantKernelTree":
        if self.feature_map.candidate_grid_ is None:
            raise RuntimeError("feature_map must be fit before the tree")
        Phi = self.feature_map.transform(X)
        Phi_ref = None
        if X_ref is not None and y_ref is not None and self.reference_gain_weight > 0:
            Phi_ref = self.feature_map.transform(X_ref)
        return self.fit_phi(Phi, y, Phi_ref=Phi_ref, y_ref=y_ref)

    def fit_phi(
        self,
        Phi: np.ndarray,
        y: np.ndarray,
        Phi_ref: Optional[np.ndarray] = None,
        y_ref: Optional[np.ndarray] = None,
    ) -> "PartitionResistantKernelTree":
        """Fit directly on a kernel embedding (vertical FL / precomputed φ)."""
        if self.feature_map.candidate_grid_ is None:
            raise RuntimeError("feature_map must be fit before the tree")
        Phi = np.asarray(Phi, dtype=float)
        self.n_features_kernel_ = Phi.shape[1]
        y = np.asarray(y)
        if self.task == "classification":
            if y_ref is not None:
                self.classes_ = np.unique(np.concatenate([y, np.asarray(y_ref)]))
            else:
                self.classes_ = np.unique(y)
            y_enc = np.searchsorted(self.classes_, y)
        else:
            y_enc = y.astype(float)
            self.classes_ = None

        self._Phi_ref = None
        self._y_ref = None
        if Phi_ref is not None and y_ref is not None and self.reference_gain_weight > 0:
            self._Phi_ref = np.asarray(Phi_ref, dtype=float)
            y_ref_arr = np.asarray(y_ref)
            self._y_ref = (
                np.searchsorted(self.classes_, y_ref_arr)
                if self.task == "classification"
                else y_ref_arr.astype(float)
            )

        ref_mask = None if self._Phi_ref is None else np.ones(len(self._Phi_ref), dtype=bool)
        self.tree_ = self._build(Phi, y_enc, depth=0, ref_mask=ref_mask)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_phi(self.feature_map.transform(X))

    def predict_phi(self, Phi: np.ndarray) -> np.ndarray:
        Phi = np.asarray(Phi, dtype=float)
        out = [self._predict_one(self.tree_, row) for row in Phi]
        if self.task == "classification":
            assert self.classes_ is not None
            idx = np.asarray(out, dtype=int)
            return self.classes_[idx]
        return np.asarray(out, dtype=float)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.task != "classification":
            raise ValueError("predict_proba is only available for classification")
        return self.predict_proba_phi(self.feature_map.transform(X))

    def predict_proba_phi(self, Phi: np.ndarray) -> np.ndarray:
        if self.task != "classification":
            raise ValueError("predict_proba_phi is only available for classification")
        assert self.classes_ is not None and self.tree_ is not None
        Phi = np.asarray(Phi, dtype=float)
        k = len(self.classes_)
        out = np.zeros((len(Phi), k), dtype=float)
        for i, row in enumerate(Phi):
            node = self.tree_
            while not node.is_leaf:
                assert node.feature is not None and node.threshold is not None
                node = node.left if row[node.feature] <= node.threshold else node.right
                assert node is not None
            assert node.value is not None
            counts = node.value.astype(float)
            if counts.shape[0] < k:
                padded = np.zeros(k, dtype=float)
                padded[: counts.shape[0]] = counts
                counts = padded
            s = counts.sum()
            out[i] = counts / s if s > 0 else np.full(k, 1.0 / k)
        return out

    def _build(
        self,
        Phi: np.ndarray,
        y: np.ndarray,
        depth: int,
        ref_mask: Optional[np.ndarray] = None,
    ) -> TreeNode:
        node = TreeNode(n_samples=len(y))
        if self.task == "classification":
            counts = np.bincount(y.astype(int), minlength=len(self.classes_))
            node.impurity = _gini(counts)
            node.value = counts.astype(float)
            leaf_pred_ready = True
        else:
            node.impurity = _mse(y)
            node.value = np.asarray([y.mean() if len(y) else 0.0])
            leaf_pred_ready = True

        stop = (
            depth >= self.max_depth
            or len(y) < self.min_samples_split
            or node.impurity <= 1e-12
        )
        if stop:
            node.is_leaf = True
            return node

        split = self._best_split(Phi, y, node.impurity, ref_mask)
        if split is None:
            node.is_leaf = True
            return node

        feat, thr, left_mask = split
        right_mask = ~left_mask
        if left_mask.sum() < self.min_samples_leaf or right_mask.sum() < self.min_samples_leaf:
            node.is_leaf = True
            return node

        node.feature = feat
        node.threshold = thr
        left_ref = right_ref = None
        if ref_mask is not None and self._Phi_ref is not None:
            col = self._Phi_ref[:, feat]
            left_ref = ref_mask & (col <= thr)
            right_ref = ref_mask & (col > thr)
        node.left = self._build(Phi[left_mask], y[left_mask], depth + 1, left_ref)
        node.right = self._build(Phi[right_mask], y[right_mask], depth + 1, right_ref)
        assert leaf_pred_ready
        return node

    def _impurity_gain(
        self, y: np.ndarray, left: np.ndarray, parent_impurity: float
    ) -> Optional[float]:
        n = len(y)
        n_l = int(left.sum())
        n_r = n - n_l
        if n_l < self.min_samples_leaf or n_r < self.min_samples_leaf:
            return None
        if self.task == "classification":
            k = len(self.classes_)
            c_l = np.bincount(y[left].astype(int), minlength=k)
            c_r = np.bincount(y[~left].astype(int), minlength=k)
            imp = (n_l * _gini(c_l) + n_r * _gini(c_r)) / n
        else:
            imp = (n_l * _mse(y[left]) + n_r * _mse(y[~left])) / n
        return parent_impurity - imp

    def _best_split(
        self,
        Phi: np.ndarray,
        y: np.ndarray,
        parent_impurity: float,
        ref_mask: Optional[np.ndarray] = None,
    ) -> Optional[Tuple[int, float, np.ndarray]]:
        grid = self.feature_map.candidate_grid_
        assert grid is not None
        best_gain = -1.0
        best: Optional[Tuple[int, float, np.ndarray]] = None
        alpha = float(np.clip(self.reference_gain_weight, 0.0, 1.0))

        ref_parent_imp = None
        if (
            alpha > 0
            and ref_mask is not None
            and self._Phi_ref is not None
            and self._y_ref is not None
            and ref_mask.any()
        ):
            y_r = self._y_ref[ref_mask]
            if self.task == "classification":
                counts = np.bincount(y_r.astype(int), minlength=len(self.classes_))
                ref_parent_imp = _gini(counts)
            else:
                ref_parent_imp = _mse(y_r)

        for j in range(Phi.shape[1]):
            col = Phi[:, j]
            for thr in grid[j]:
                left = col <= thr
                local_gain = self._impurity_gain(y, left, parent_impurity)
                if local_gain is None:
                    continue
                gain = local_gain
                if alpha > 0 and ref_parent_imp is not None and self._Phi_ref is not None:
                    assert self._y_ref is not None and ref_mask is not None
                    ref_left_full = ref_mask & (self._Phi_ref[:, j] <= thr)
                    # gains on the reference subset currently in this node
                    y_r = self._y_ref[ref_mask]
                    left_r = self._Phi_ref[ref_mask, j] <= thr
                    ref_gain = self._impurity_gain(y_r, left_r, ref_parent_imp)
                    if ref_gain is None:
                        continue
                    gain = (1.0 - alpha) * local_gain + alpha * ref_gain
                    _ = ref_left_full  # kept for clarity / future use
                better = gain > best_gain + 1e-15
                tie = abs(gain - best_gain) <= 1e-15 and best is not None
                if better or (
                    tie
                    and (
                        j < best[0]
                        or (j == best[0] and thr < best[1])
                    )
                ):
                    best_gain = gain
                    best = (j, float(thr), left)

        if best is None or best_gain <= 0:
            return None
        return best

    def _predict_one(self, node: Optional[TreeNode], row: np.ndarray) -> float:
        assert node is not None
        while not node.is_leaf:
            assert node.feature is not None and node.threshold is not None
            if row[node.feature] <= node.threshold:
                node = node.left
            else:
                node = node.right
            assert node is not None
        assert node.value is not None
        if self.task == "classification":
            return int(np.argmax(node.value))
        return float(node.value[0])

    def structure_path_list(self) -> List[Tuple[int, float]]:
        """Ordered list of (feature, threshold) for internal nodes (pre-order)."""
        paths: List[Tuple[int, float]] = []

        def walk(n: Optional[TreeNode]) -> None:
            if n is None or n.is_leaf:
                return
            assert n.feature is not None and n.threshold is not None
            paths.append((n.feature, round(n.threshold, 8)))
            walk(n.left)
            walk(n.right)

        walk(self.tree_)
        return paths
