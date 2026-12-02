"""Partition-Resistant Kernel Decision Tree (PRKDT)."""

from .kernel_map import KernelFeatureMap
from .tree import PartitionResistantKernelTree, TreeNode
from .estimators import PRKDTClassifier, PRKDTRegressor
from .conformal import (
    SplitConformalClassifierState,
    SplitConformalRegressorState,
    conformal_quantile,
)
from .consensus import ConsensusKernelTree
from .anchored import AnchoredKernelTree
from .similarity import tree_structure_signature, signature_similarity
from .vertical import (
    VerticalParty,
    VerticalKernelCoordinator,
    VerticalFLSession,
    shard_features_vertically,
    vertical_equals_central,
)
from .streaming import StreamingLandmarkMap, StreamingVerticalLandmarks, QuantileSketch
from .backends import mlx_available, resolve_backend, mlx_device_info

__all__ = [
    "KernelFeatureMap",
    "TreeNode",
    "PartitionResistantKernelTree",
    "PRKDTClassifier",
    "PRKDTRegressor",
    "SplitConformalClassifierState",
    "SplitConformalRegressorState",
    "conformal_quantile",
    "ConsensusKernelTree",
    "AnchoredKernelTree",
    "tree_structure_signature",
    "signature_similarity",
    "VerticalParty",
    "VerticalKernelCoordinator",
    "VerticalFLSession",
    "shard_features_vertically",
    "vertical_equals_central",
    "StreamingLandmarkMap",
    "StreamingVerticalLandmarks",
    "QuantileSketch",
    "mlx_available",
    "resolve_backend",
    "mlx_device_info",
]

__version__ = "0.4.0"
