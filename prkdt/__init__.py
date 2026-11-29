"""Partition-Resistant Kernel Decision Tree (PRKDT)."""

from .kernel_map import KernelFeatureMap
from .tree import PartitionResistantKernelTree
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

__all__ = [
    "KernelFeatureMap",
    "PartitionResistantKernelTree",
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
]

__version__ = "0.2.0"
