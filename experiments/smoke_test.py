#!/usr/bin/env python3
"""Fast sanity checks for PRKDT invariants."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.datasets import make_classification, make_moons

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from prkdt import (  # noqa: E402
    AnchoredKernelTree,
    ConsensusKernelTree,
    KernelFeatureMap,
    PRKDTClassifier,
    PRKDTRegressor,
    PartitionResistantKernelTree,
    StreamingLandmarkMap,
    VerticalFLSession,
    VerticalKernelCoordinator,
    shard_features_vertically,
    tree_structure_signature,
    vertical_equals_central,
)


def main() -> None:
    X, y = make_moons(n_samples=400, noise=0.15, random_state=0)
    fmap = KernelFeatureMap(method="nystrom", n_components=16, random_state=0).fit(X)

    # Predictions have correct shape
    tree = PartitionResistantKernelTree(feature_map=fmap, max_depth=3).fit(X, y)
    pred = tree.predict(X)
    assert pred.shape == y.shape

    # Anchored: identical structure across disjoint shards
    anchored = AnchoredKernelTree(feature_map=fmap, max_depth=3).fit_reference(X, y)
    a0 = anchored.adapt(X[:200], y[:200])
    a1 = anchored.adapt(X[200:], y[200:])
    assert tree_structure_signature(a0) == tree_structure_signature(a1)

    # Consensus: order-invariant identical tree
    parts = [(X[:200], y[:200]), (X[200:], y[200:])]
    c1 = ConsensusKernelTree(feature_map=fmap, max_depth=3).fit_partitions(parts)
    c2 = ConsensusKernelTree(feature_map=fmap, max_depth=3).fit_partitions(list(reversed(parts)))
    assert tree_structure_signature(c1.tree_) == tree_structure_signature(c2.tree_)

    # RFF path works
    fmap_rff = KernelFeatureMap(method="rff", n_components=16, random_state=1).fit(X)
    PartitionResistantKernelTree(feature_map=fmap_rff, max_depth=2).fit(X, y)

    # Vertical FL: product kernel ≡ centralized
    Xh, yh = make_classification(n_samples=300, n_features=9, n_informative=6, random_state=0)
    eq = vertical_equals_central(Xh, n_parties=3, n_components=12, random_state=0)
    assert eq["equivalent"], eq
    parties = shard_features_vertically(Xh, n_parties=3, random_state=0)
    session = VerticalFLSession(
        coordinator=VerticalKernelCoordinator(
            n_components=12, shared_gamma=1.0 / 9, random_state=0
        ),
        parties=parties,
        labels=yh,
    )
    fmap_v = session.fit()
    Phi = session.transform()
    tv = PartitionResistantKernelTree(feature_map=fmap_v, max_depth=2).fit_phi(Phi, yh)
    assert tv.predict_phi(Phi).shape == yh.shape

    # Streaming landmarks
    stream = StreamingLandmarkMap(n_components=12, rebuild_every=3, random_state=0)
    for batch in np.array_split(Xh, 5):
        stream.partial_fit(batch)
    stream.partial_fit(Xh[-10:], force_rebuild=True)
    assert stream.feature_map.candidate_grid_ is not None
    assert stream.total_rebuilds_ >= 1

    # sklearn-style API + conformal
    clf = PRKDTClassifier(
        n_components=12, max_depth=3, conformal=True, conformal_method="threshold",
        conformal_size=0.25, alpha=0.2, random_state=0,
    ).fit(Xh, yh)
    assert clf.predict_proba(Xh[:5]).shape[1] == len(clf.classes_)
    assert len(clf.predict_set(Xh[:5])) == 5

    from sklearn.datasets import make_regression

    Xr, yr = make_regression(n_samples=200, n_features=5, noise=5.0, random_state=0)
    reg = PRKDTRegressor(
        n_components=10, max_depth=3, conformal=True, conformal_size=0.25, alpha=0.2, random_state=0
    ).fit(Xr, yr)
    assert reg.predict_interval(Xr[:5]).shape == (5, 2)

    print("smoke_test: OK")


if __name__ == "__main__":
    main()
