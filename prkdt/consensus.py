"""Consensus / federated builder: identical tree across data partitions.

Each partition evaluates the *same* fixed candidate grid on the shared kernel
map and ships only histogram / moment statistics. The coordinator picks one
global split per node; every partition applies that identical split. The
resulting tree is bit-identical regardless of how samples were sharded.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .kernel_map import KernelFeatureMap
from .tree import PartitionResistantKernelTree, TreeNode, _gini


@dataclass
class NodeStats:
    """Aggregatable leaf / node statistics for one candidate evaluation region."""

    class_counts: np.ndarray  # shape (n_classes,)

    def merge(self, other: "NodeStats") -> "NodeStats":
        return NodeStats(self.class_counts + other.class_counts)

    @property
    def n(self) -> int:
        return int(self.class_counts.sum())

    @property
    def impurity(self) -> float:
        return _gini(self.class_counts)


def local_region_stats(
    Phi: np.ndarray,
    y: np.ndarray,
    n_classes: int,
    mask: np.ndarray,
) -> NodeStats:
    yy = y[mask].astype(int)
    counts = np.bincount(yy, minlength=n_classes).astype(float)
    return NodeStats(counts)


def local_candidate_stats(
    Phi: np.ndarray,
    y: np.ndarray,
    n_classes: int,
    mask: np.ndarray,
    grid: np.ndarray,
    min_samples_leaf: int,
) -> Dict[Tuple[int, int], Tuple[NodeStats, NodeStats]]:
    """For each (feature_j, threshold_t_index) return (left_stats, right_stats)."""
    out: Dict[Tuple[int, int], Tuple[NodeStats, NodeStats]] = {}
    idx = np.where(mask)[0]
    if idx.size == 0:
        return out
    Phi_m = Phi[idx]
    y_m = y[idx].astype(int)
    for j in range(Phi_m.shape[1]):
        col = Phi_m[:, j]
        for t_i, thr in enumerate(grid[j]):
            left = col <= thr
            n_l = int(left.sum())
            n_r = len(col) - n_l
            if n_l < min_samples_leaf or n_r < min_samples_leaf:
                continue
            c_l = np.bincount(y_m[left], minlength=n_classes).astype(float)
            c_r = np.bincount(y_m[~left], minlength=n_classes).astype(float)
            out[(j, t_i)] = (NodeStats(c_l), NodeStats(c_r))
    return out


@dataclass
class ConsensusKernelTree:
    """Build one identical tree from many partitions via aggregated stats."""

    feature_map: KernelFeatureMap
    max_depth: int = 4
    min_samples_split: int = 8
    min_samples_leaf: int = 4
    classes_: Optional[np.ndarray] = field(default=None, init=False)
    tree_: Optional[TreeNode] = field(default=None, init=False)

    def fit_partitions(
        self, partitions: Sequence[Tuple[np.ndarray, np.ndarray]]
    ) -> "ConsensusKernelTree":
        if self.feature_map.candidate_grid_ is None:
            raise RuntimeError("feature_map must be fit first")
        phi_parts = [(self.feature_map.transform(X), y) for X, y in partitions]
        return self.fit_phi_partitions(phi_parts)

    def fit_phi_partitions(
        self, partitions: Sequence[Tuple[np.ndarray, np.ndarray]]
    ) -> "ConsensusKernelTree":
        """Consensus fit from precomputed φ partitions (vertical FL safe)."""
        if self.feature_map.candidate_grid_ is None:
            raise RuntimeError("feature_map must be fit first")
        all_y = np.concatenate([np.asarray(y) for _, y in partitions])
        self.classes_ = np.unique(all_y)
        n_classes = len(self.classes_)
        encoded: List[Tuple[np.ndarray, np.ndarray]] = []
        for Phi, y in partitions:
            y_enc = np.searchsorted(self.classes_, np.asarray(y))
            encoded.append((np.asarray(Phi, dtype=float), y_enc))
        masks = [np.ones(len(y), dtype=bool) for _, y in encoded]
        self.tree_ = self._build_node(encoded, masks, depth=0, n_classes=n_classes)
        return self

    def _aggregate_region(
        self, encoded: List[Tuple[np.ndarray, np.ndarray]], masks: List[np.ndarray], n_classes: int
    ) -> NodeStats:
        stats = NodeStats(np.zeros(n_classes, dtype=float))
        for (Phi, y), mask in zip(encoded, masks):
            stats = stats.merge(local_region_stats(Phi, y, n_classes, mask))
        return stats

    def _build_node(
        self,
        encoded: List[Tuple[np.ndarray, np.ndarray]],
        masks: List[np.ndarray],
        depth: int,
        n_classes: int,
    ) -> TreeNode:
        region = self._aggregate_region(encoded, masks, n_classes)
        node = TreeNode(
            n_samples=region.n,
            impurity=region.impurity,
            value=region.class_counts.copy(),
        )
        if depth >= self.max_depth or region.n < self.min_samples_split or region.impurity <= 1e-12:
            node.is_leaf = True
            return node

        grid = self.feature_map.candidate_grid_
        assert grid is not None

        # Merge candidate stats from all partitions
        merged: Dict[Tuple[int, int], Tuple[NodeStats, NodeStats]] = {}
        for (Phi, y), mask in zip(encoded, masks):
            local = local_candidate_stats(
                Phi, y, n_classes, mask, grid, self.min_samples_leaf
            )
            for key, (L, R) in local.items():
                if key not in merged:
                    merged[key] = (L, R)
                else:
                    mL, mR = merged[key]
                    merged[key] = (mL.merge(L), mR.merge(R))

        best_gain = -1.0
        best_key: Optional[Tuple[int, int]] = None
        for key in sorted(merged.keys()):  # deterministic iteration
            L, R = merged[key]
            if L.n < self.min_samples_leaf or R.n < self.min_samples_leaf:
                continue
            n = L.n + R.n
            imp = (L.n * L.impurity + R.n * R.impurity) / n
            gain = region.impurity - imp
            if gain > best_gain + 1e-15 or (
                abs(gain - best_gain) <= 1e-15 and (best_key is None or key < best_key)
            ):
                best_gain = gain
                best_key = key

        if best_key is None or best_gain <= 0:
            node.is_leaf = True
            return node

        j, t_i = best_key
        thr = float(grid[j, t_i])
        node.feature = j
        node.threshold = thr

        left_masks = []
        right_masks = []
        for (Phi, _), mask in zip(encoded, masks):
            left = mask & (Phi[:, j] <= thr)
            right = mask & (Phi[:, j] > thr)
            left_masks.append(left)
            right_masks.append(right)

        node.left = self._build_node(encoded, left_masks, depth + 1, n_classes)
        node.right = self._build_node(encoded, right_masks, depth + 1, n_classes)
        return node

    def as_prkdt(self) -> PartitionResistantKernelTree:
        """Wrap the consensus tree for prediction via PartitionResistantKernelTree API."""
        est = PartitionResistantKernelTree(
            feature_map=self.feature_map,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            task="classification",
        )
        est.classes_ = self.classes_
        est.tree_ = self.tree_
        est.n_features_kernel_ = (
            None if self.feature_map.candidate_grid_ is None else self.feature_map.candidate_grid_.shape[0]
        )
        return est
