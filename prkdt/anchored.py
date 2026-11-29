"""Reference-anchored kernel tree: freeze structure on a shared reference set.

Grow the tree once on ``(X_ref, y_ref)`` inside the shared kernel map. Every
data partition then reuses that exact structure and only updates leaf
distributions. The grown topology is identical for every partition by
construction — the strongest form of partition resistance.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .kernel_map import KernelFeatureMap
from .tree import PartitionResistantKernelTree, TreeNode


def _clone_structure(node: TreeNode) -> TreeNode:
    """Deep-copy topology; zero out leaf values for later refill."""
    out = TreeNode(
        feature=node.feature,
        threshold=node.threshold,
        is_leaf=node.is_leaf,
        n_samples=0,
        impurity=0.0,
        value=None if node.value is None else np.zeros_like(node.value),
    )
    if not node.is_leaf:
        out.left = _clone_structure(node.left) if node.left else None
        out.right = _clone_structure(node.right) if node.right else None
    return out


def _refill_leaves(
    node: TreeNode,
    Phi: np.ndarray,
    y: np.ndarray,
    n_classes: int,
    mask: Optional[np.ndarray] = None,
) -> None:
    if mask is None:
        mask = np.ones(len(y), dtype=bool)
    idx = np.where(mask)[0]
    node.n_samples = int(idx.size)
    if node.is_leaf:
        counts = np.bincount(y[idx].astype(int), minlength=n_classes).astype(float)
        node.value = counts
        total = counts.sum()
        node.impurity = 0.0 if total <= 0 else float(1.0 - np.sum((counts / total) ** 2))
        return
    assert node.feature is not None and node.threshold is not None
    left = mask & (Phi[:, node.feature] <= node.threshold)
    right = mask & (Phi[:, node.feature] > node.threshold)
    if node.left:
        _refill_leaves(node.left, Phi, y, n_classes, left)
    if node.right:
        _refill_leaves(node.right, Phi, y, n_classes, right)
    # parent value = sum of children
    lv = node.left.value if node.left and node.left.value is not None else np.zeros(n_classes)
    rv = node.right.value if node.right and node.right.value is not None else np.zeros(n_classes)
    node.value = lv + rv
    total = node.value.sum()
    node.impurity = 0.0 if total <= 0 else float(1.0 - np.sum((node.value / total) ** 2))


@dataclass
class AnchoredKernelTree:
    """Identical tree structure for every partition, leaves adapted locally."""

    feature_map: KernelFeatureMap
    max_depth: int = 4
    min_samples_split: int = 8
    min_samples_leaf: int = 4
    skeleton_: Optional[TreeNode] = field(default=None, init=False)
    classes_: Optional[np.ndarray] = field(default=None, init=False)
    reference_tree_: Optional[PartitionResistantKernelTree] = field(default=None, init=False)

    def fit_reference(self, X_ref: np.ndarray, y_ref: np.ndarray) -> "AnchoredKernelTree":
        if self.feature_map.candidate_grid_ is None:
            raise RuntimeError("feature_map must be fit first")
        self.reference_tree_ = PartitionResistantKernelTree(
            feature_map=self.feature_map,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            task="classification",
        ).fit(X_ref, y_ref)
        self.classes_ = self.reference_tree_.classes_
        self.skeleton_ = _clone_structure(self.reference_tree_.tree_)
        return self

    def adapt(self, X: np.ndarray, y: np.ndarray) -> PartitionResistantKernelTree:
        """Route a partition through the frozen skeleton; refresh leaf counts."""
        if self.skeleton_ is None or self.classes_ is None:
            raise RuntimeError("call fit_reference before adapt")
        Phi = self.feature_map.transform(X)
        y_enc = np.searchsorted(self.classes_, np.asarray(y))
        tree = _clone_structure(self.skeleton_)
        _refill_leaves(tree, Phi, y_enc, len(self.classes_))
        est = PartitionResistantKernelTree(
            feature_map=self.feature_map,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            task="classification",
        )
        est.classes_ = self.classes_
        est.tree_ = tree
        est.n_features_kernel_ = Phi.shape[1]
        return est
