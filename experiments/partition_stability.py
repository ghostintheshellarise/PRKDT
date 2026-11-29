#!/usr/bin/env python3
"""Compare partition stability: vanilla CART vs PRKDT modes vs consensus/anchored."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.datasets import make_classification, make_moons
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from prkdt import (  # noqa: E402
    AnchoredKernelTree,
    ConsensusKernelTree,
    KernelFeatureMap,
    PartitionResistantKernelTree,
    signature_similarity,
    tree_structure_signature,
)
from prkdt.similarity import pairwise_mean_similarity  # noqa: E402


def cart_signature(clf: DecisionTreeClassifier) -> tuple:
    t = clf.tree_
    paths = []

    def walk(node: int) -> None:
        if t.feature[node] < 0:
            return
        paths.append((int(t.feature[node]), round(float(t.threshold[node]), 8)))
        walk(int(t.children_left[node]))
        walk(int(t.children_right[node]))

    walk(0)
    return tuple(paths)


def split_partitions(X, y, n_parts: int, rng: np.random.Generator):
    idx = rng.permutation(len(y))
    return [(X[chunk], y[chunk]) for chunk in np.array_split(idx, n_parts)]


def identical_pair_rate(sigs) -> float:
    n = len(sigs)
    if n < 2:
        return 1.0
    n_pairs = n * (n - 1) // 2
    hits = sum(1 for i in range(n) for j in range(i + 1, n) if sigs[i] == sigs[j])
    return hits / n_pairs


def run_dataset(name: str, X: np.ndarray, y: np.ndarray, n_parts: int = 4, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    parts = split_partitions(X, y, n_parts, rng)

    fmap = KernelFeatureMap(
        method="nystrom",
        n_components=24,
        kernel="rbf",
        landmark_strategy="farthest",
        random_state=seed,
    ).fit(X, n_thresholds=20)

    fmap_rff = KernelFeatureMap(
        method="rff", n_components=24, kernel="rbf", random_state=seed
    ).fit(X, n_thresholds=20)

    cart_sigs, local_sigs, blend_sigs, rff_sigs, anchored_sigs = [], [], [], [], []
    cart_acc, local_acc, blend_acc, anchored_acc = [], [], [], []

    anchored = AnchoredKernelTree(feature_map=fmap, max_depth=4).fit_reference(X, y)

    for Xp, yp in parts:
        cart = DecisionTreeClassifier(
            max_depth=4, min_samples_split=8, min_samples_leaf=4, random_state=seed
        )
        cart.fit(Xp, yp)
        cart_sigs.append(cart_signature(cart))
        cart_acc.append(float(np.mean(cart.predict(X) == y)))

        local = PartitionResistantKernelTree(feature_map=fmap, max_depth=4).fit(Xp, yp)
        local_sigs.append(tree_structure_signature(local))
        local_acc.append(float(np.mean(local.predict(X) == y)))

        blend = PartitionResistantKernelTree(
            feature_map=fmap, max_depth=4, reference_gain_weight=0.7
        ).fit(Xp, yp, X_ref=X, y_ref=y)
        blend_sigs.append(tree_structure_signature(blend))
        blend_acc.append(float(np.mean(blend.predict(X) == y)))

        rff = PartitionResistantKernelTree(feature_map=fmap_rff, max_depth=4).fit(Xp, yp)
        rff_sigs.append(tree_structure_signature(rff))

        adapted = anchored.adapt(Xp, yp)
        anchored_sigs.append(tree_structure_signature(adapted))
        anchored_acc.append(float(np.mean(adapted.predict(X) == y)))

    consensus = ConsensusKernelTree(feature_map=fmap, max_depth=4).fit_partitions(parts)
    cons_sig = tree_structure_signature(consensus.tree_)
    consensus2 = ConsensusKernelTree(feature_map=fmap, max_depth=4).fit_partitions(
        list(reversed(parts))
    )
    cons_sig2 = tree_structure_signature(consensus2.tree_)
    cons_est = consensus.as_prkdt()
    cons_acc = float(np.mean(cons_est.predict(X) == y))

    methods = {
        "vanilla_cart": cart_sigs,
        "prkdt_local": local_sigs,
        "prkdt_rff": rff_sigs,
        "prkdt_ref_blend": blend_sigs,
        "anchored": anchored_sigs,
    }

    return {
        "dataset": name,
        "n_samples": int(len(y)),
        "n_features": int(X.shape[1]),
        "n_partitions": n_parts,
        "mean_structure_similarity": {
            k: pairwise_mean_similarity(v) for k, v in methods.items()
        },
        "identical_pair_rate": {
            **{k: identical_pair_rate(v) for k, v in methods.items()},
            "consensus": 1.0 if cons_sig == cons_sig2 else 0.0,
        },
        "mean_accuracy_on_full": {
            "vanilla_cart": float(np.mean(cart_acc)),
            "prkdt_local": float(np.mean(local_acc)),
            "prkdt_ref_blend": float(np.mean(blend_acc)),
            "anchored": float(np.mean(anchored_acc)),
            "consensus": cons_acc,
        },
        "consensus_order_invariant": cons_sig == cons_sig2,
        "anchored_all_identical": len(set(anchored_sigs)) == 1,
        "pair_similarities": {
            k: [
                signature_similarity(v[i], v[j])
                for i in range(n_parts)
                for j in range(i + 1, n_parts)
            ]
            for k, v in methods.items()
        },
        "example_signatures": {
            "cart_part0": [list(x) for x in cart_sigs[0][:6]],
            "cart_part1": [list(x) for x in cart_sigs[1][:6]],
            "prkdt_local_part0": [list(x) for x in local_sigs[0][:6]],
            "prkdt_local_part1": [list(x) for x in local_sigs[1][:6]],
            "anchored_part0": [list(x) for x in anchored_sigs[0][:6]],
            "anchored_part1": [list(x) for x in anchored_sigs[1][:6]],
            "consensus": [list(x) for x in cons_sig[:6]],
        },
    }


def main() -> None:
    results = []

    X1, y1 = make_moons(n_samples=800, noise=0.2, random_state=0)
    results.append(run_dataset("moons", X1, y1, n_parts=4, seed=0))

    X2, y2 = make_classification(
        n_samples=1200,
        n_features=10,
        n_informative=6,
        n_redundant=2,
        n_clusters_per_class=2,
        random_state=1,
    )
    results.append(run_dataset("synthetic_10d", X2, y2, n_parts=5, seed=1))

    X3, y3 = make_classification(
        n_samples=1000,
        n_features=4,
        n_informative=3,
        n_redundant=0,
        n_clusters_per_class=1,
        random_state=2,
    )
    results.append(run_dataset("synthetic_4d", X3, y3, n_parts=4, seed=2))

    out_dir = ROOT / "experiments" / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "partition_stability.json"
    payload = {"results": results}
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)

    # Compact summary for stdout
    summary = []
    for r in results:
        summary.append(
            {
                "dataset": r["dataset"],
                "mean_structure_similarity": r["mean_structure_similarity"],
                "identical_pair_rate": r["identical_pair_rate"],
                "mean_accuracy_on_full": r["mean_accuracy_on_full"],
                "consensus_order_invariant": r["consensus_order_invariant"],
                "anchored_all_identical": r["anchored_all_identical"],
            }
        )
    print(json.dumps({"summary": summary}, indent=2))
    print(f"\nWrote {out_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
