"""Tree structure signatures and similarity for partition-stability experiments."""

from __future__ import annotations

from typing import List, Sequence, Tuple, Union

import numpy as np

from .tree import PartitionResistantKernelTree, TreeNode


def tree_structure_signature(
    tree: Union[PartitionResistantKernelTree, TreeNode],
) -> Tuple[Tuple[int, float], ...]:
    """Pre-order (feature, rounded_threshold) pairs for internal nodes."""
    if isinstance(tree, PartitionResistantKernelTree):
        return tuple(tree.structure_path_list())
    paths: List[Tuple[int, float]] = []

    def walk(n: TreeNode | None) -> None:
        if n is None or n.is_leaf:
            return
        assert n.feature is not None and n.threshold is not None
        paths.append((n.feature, round(n.threshold, 8)))
        walk(n.left)
        walk(n.right)

    walk(tree)
    return tuple(paths)


def signature_similarity(a: Sequence[Tuple[int, float]], b: Sequence[Tuple[int, float]]) -> float:
    """Jaccard similarity over internal-node (feature, threshold) sets, with order bonus.

    Returns a score in [0, 1]. Identical trees → 1.0.
    """
    if len(a) == 0 and len(b) == 0:
        return 1.0
    sa, sb = set(a), set(b)
    jaccard = len(sa & sb) / len(sa | sb) if (sa or sb) else 1.0
    # Prefix agreement rewards identical growth order
    m = min(len(a), len(b))
    if m == 0:
        prefix = 0.0
    else:
        agree = sum(1 for i in range(m) if a[i] == b[i])
        prefix = agree / max(len(a), len(b))
    return float(0.5 * jaccard + 0.5 * prefix)


def pairwise_mean_similarity(sigs: Sequence[Sequence[Tuple[int, float]]]) -> float:
    if len(sigs) < 2:
        return 1.0
    scores = []
    for i in range(len(sigs)):
        for j in range(i + 1, len(sigs)):
            scores.append(signature_similarity(sigs[i], sigs[j]))
    return float(np.mean(scores))
