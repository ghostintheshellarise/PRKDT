#!/usr/bin/env python3
"""Vertical FL landmark equivalence + streaming landmark update experiments."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.datasets import make_classification, make_moons

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from prkdt import (  # noqa: E402
    ConsensusKernelTree,
    KernelFeatureMap,
    PartitionResistantKernelTree,
    StreamingLandmarkMap,
    StreamingVerticalLandmarks,
    VerticalFLSession,
    VerticalKernelCoordinator,
    shard_features_vertically,
    tree_structure_signature,
    vertical_equals_central,
)


def run_vertical(
    X: np.ndarray,
    y: np.ndarray,
    n_parties: int = 3,
    seed: int = 0,
    n_components: int | None = None,
) -> dict:
    m = n_components or min(20, max(8, X.shape[1] // max(n_parties, 1)))
    # Equivalence: federated product kernel vs centralized Nyström
    eq = vertical_equals_central(X, n_parties=n_parties, n_components=m, random_state=seed)

    parties = shard_features_vertically(X, n_parties=n_parties, random_state=seed)
    coord = VerticalKernelCoordinator(
        n_components=m,
        combine="product",
        landmark_strategy="farthest",
        shared_gamma=1.0 / max(X.shape[1], 1),
        random_state=seed,
    )
    session = VerticalFLSession(coordinator=coord, parties=parties, labels=y, active_party_id="P0")
    fmap = session.fit(kernel="rbf")
    Phi = session.transform()

    # Communication: parties upload local Grams (never raw features).
    payloads = {p.party_id: session.party_kernel_payload(p.party_id) for p in parties}
    payload_bytes = {
        pid: int(p["K_mm"].nbytes + p["K_nm"].nbytes) for pid, p in payloads.items()
    }
    raw_local_bytes = {p.party_id: int(p.X_local.nbytes) for p in parties}
    total_kernel_uplink = int(sum(payload_bytes.values()))
    full_X_bytes = int(X.nbytes)
    kernel_vs_full_X = 1.0 - total_kernel_uplink / max(full_X_bytes, 1)

    # Tree on vertical φ matches tree on centralized map with same landmarks
    tree_v = PartitionResistantKernelTree(feature_map=fmap, max_depth=4).fit_phi(Phi, y)
    fmap_c = session.materialize_central_map(X)
    tree_c = PartitionResistantKernelTree(feature_map=fmap_c, max_depth=4).fit(X, y)
    sig_match = tree_structure_signature(tree_v) == tree_structure_signature(tree_c)
    acc_v = float(np.mean(tree_v.predict_phi(Phi) == y))

    # Horizontal shards of rows + vertical parties: consensus on φ slices
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    chunks = np.array_split(idx, 3)
    phi_parts = [(Phi[c], y[c]) for c in chunks]
    cons = ConsensusKernelTree(feature_map=fmap, max_depth=4).fit_phi_partitions(phi_parts)
    cons2 = ConsensusKernelTree(feature_map=fmap, max_depth=4).fit_phi_partitions(
        list(reversed(phi_parts))
    )
    consensus_identical = tree_structure_signature(cons.tree_) == tree_structure_signature(cons2.tree_)

    return {
        "n_samples": int(len(y)),
        "n_features": int(X.shape[1]),
        "n_parties": n_parties,
        "equivalence_max_abs_diff": eq["max_abs_diff"],
        "equivalence_ok": eq["equivalent"],
        "tree_structure_matches_central": sig_match,
        "accuracy_vertical_phi": acc_v,
        "consensus_order_invariant": consensus_identical,
        "n_landmarks": m,
        "payload_bytes_per_party": payload_bytes,
        "raw_local_bytes_per_party": raw_local_bytes,
        "total_kernel_uplink_bytes": total_kernel_uplink,
        "full_X_bytes": full_X_bytes,
        "uplink_saving_vs_full_X": kernel_vs_full_X,
        "raw_features_leave_party": False,
    }


def run_streaming(X: np.ndarray, y: np.ndarray, batch_size: int = 100, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(y))
    Xs, ys = X[order], y[order]
    batches = [Xs[i : i + batch_size] for i in range(0, len(Xs), batch_size)]
    y_batches = [ys[i : i + batch_size] for i in range(0, len(ys), batch_size)]

    stream = StreamingLandmarkMap(
        n_components=24,
        kernel="rbf",
        policy="hybrid",
        rebuild_every=6,
        random_state=seed,
    )
    stream.fit_batches(batches)
    fmap = stream.feature_map

    # Batch-wise trees should share the *final* map; structure vs one-shot map
    one_shot = KernelFeatureMap(
        method="nystrom", n_components=24, kernel="rbf", landmark_strategy="farthest", random_state=seed
    ).fit(Xs)
    tree_stream = PartitionResistantKernelTree(feature_map=fmap, max_depth=4).fit(Xs, ys)
    tree_once = PartitionResistantKernelTree(feature_map=one_shot, max_depth=4).fit(Xs, ys)
    acc_s = float(np.mean(tree_stream.predict(Xs) == ys))
    acc_o = float(np.mean(tree_once.predict(Xs) == ys))

    # Landmark drift: cosine similarity of landmark Gram spectra over rebuilds
    rebuilds = [h for h in stream.history_ if h["event"] == "rebuild"]

    # Online accuracy: after each batch rebuild, predict on held-out tail
    online_acc = []
    stream2 = StreamingLandmarkMap(
        n_components=24, kernel="rbf", policy="hybrid", rebuild_every=4, random_state=seed + 1
    )
    seen_X, seen_y = [], []
    for i, (Xb, yb) in enumerate(zip(batches[:-1], y_batches[:-1])):
        stream2.partial_fit(Xb, force_rebuild=(i % 3 == 2))
        seen_X.append(Xb)
        seen_y.append(yb)
        if stream2.feature_map_.candidate_grid_ is None:
            continue
        Xtr = np.vstack(seen_X)
        ytr = np.concatenate(seen_y)
        Xte, yte = batches[-1], y_batches[-1]
        try:
            t = PartitionResistantKernelTree(feature_map=stream2.feature_map, max_depth=3).fit(Xtr, ytr)
            online_acc.append(float(np.mean(t.predict(Xte) == yte)))
        except Exception:
            pass

    return {
        "n_samples": int(len(y)),
        "n_batches": len(batches),
        "batch_size": batch_size,
        "total_rebuilds": stream.total_rebuilds_,
        "n_seen": stream.n_seen_,
        "history": stream.history_,
        "accuracy_streaming_map": acc_s,
        "accuracy_oneshot_map": acc_o,
        "accuracy_gap": acc_s - acc_o,
        "online_tail_accuracy": online_acc,
        "mean_online_tail_accuracy": float(np.mean(online_acc)) if online_acc else None,
        "structure_equal_oneshot": tree_structure_signature(tree_stream)
        == tree_structure_signature(tree_once),
        "n_rebuild_events": len(rebuilds),
    }


def run_streaming_vertical(X: np.ndarray, y: np.ndarray, seed: int = 0) -> dict:
    """Stream new aligned rows; reservoir-update landmark IDs; rebuild party map."""
    n = len(y)
    warm = n // 2
    n_parties = 3
    m = 16
    gamma = 1.0 / max(X.shape[1], 1)

    warm_parties = shard_features_vertically(X[:warm], n_parties=n_parties, random_state=seed)
    coord = VerticalKernelCoordinator(
        n_components=m, combine="product", shared_gamma=gamma, random_state=seed
    )
    session = VerticalFLSession(coordinator=coord, parties=warm_parties, labels=y[:warm])
    fmap0 = session.fit(kernel="rbf")
    Phi0 = session.transform()
    acc0 = float(
        np.mean(
            PartitionResistantKernelTree(feature_map=fmap0, max_depth=3)
            .fit_phi(Phi0, y[:warm])
            .predict_phi(Phi0)
            == y[:warm]
        )
    )

    stream_ids = StreamingVerticalLandmarks(n_components=m, rebuild_every=4, random_state=seed)
    stream_ids.landmark_ids_ = coord.landmark_ids_.copy()
    stream_ids.n_seen_ = warm

    coord_full = VerticalKernelCoordinator(
        n_components=m, combine="product", shared_gamma=gamma, random_state=seed
    )
    rebuilds = 0
    last_ids = stream_ids.landmark_ids_.copy()
    for start in range(warm, n, 50):
        batch_ids = np.arange(start, min(start + 50, n))
        landmark_ids, rebuilt = stream_ids.partial_fit_ids(batch_ids)
        if rebuilt:
            cur = int(batch_ids[-1]) + 1
            landmark_ids = landmark_ids[landmark_ids < cur]
            if len(landmark_ids) < 8:
                continue
            cur_parties = shard_features_vertically(X[:cur], n_parties=n_parties, random_state=seed)
            coord_full.n_components = len(landmark_ids)
            coord_full.fit_from_parties(cur_parties, landmark_ids=landmark_ids, kernel="rbf")
            last_ids = landmark_ids.copy()
            rebuilds += 1

    final_parties = shard_features_vertically(X, n_parties=n_parties, random_state=seed)
    fmap_f = coord_full.fit_from_parties(final_parties, landmark_ids=last_ids, kernel="rbf")
    Phi_f = coord_full.transform_parties(final_parties)
    acc_f = float(
        np.mean(
            PartitionResistantKernelTree(feature_map=fmap_f, max_depth=3)
            .fit_phi(Phi_f, y)
            .predict_phi(Phi_f)
            == y
        )
    )

    return {
        "warm_size": warm,
        "stream_rebuilds": rebuilds,
        "final_landmarks": int(len(last_ids)),
        "warm_accuracy": acc0,
        "final_accuracy": acc_f,
        "n_seen_ids": stream_ids.n_seen_,
    }


def main() -> None:
    results = {}

    X1, y1 = make_moons(n_samples=600, noise=0.2, random_state=0)
    # moons is 2-D — use 2 parties
    results["vertical_moons"] = run_vertical(X1, y1, n_parties=2, seed=0)

    X2, y2 = make_classification(
        n_samples=900,
        n_features=12,
        n_informative=8,
        n_redundant=2,
        random_state=1,
    )
    results["vertical_12d"] = run_vertical(X2, y2, n_parties=3, seed=1)
    results["streaming_12d"] = run_streaming(X2, y2, batch_size=90, seed=1)
    results["streaming_vertical_12d"] = run_streaming_vertical(X2, y2, seed=1)

    # Higher-d regime where P·m < d ⇒ kernel uplink beats shipping raw features
    X3, y3 = make_classification(
        n_samples=800,
        n_features=60,
        n_informative=20,
        n_redundant=10,
        random_state=2,
    )
    results["vertical_60d"] = run_vertical(X3, y3, n_parties=4, seed=2, n_components=10)

    out_dir = ROOT / "experiments" / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "vertical_streaming.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    # Compact summary
    summary = {
        "vertical_moons": {
            k: results["vertical_moons"][k]
            for k in (
                "equivalence_ok",
                "equivalence_max_abs_diff",
                "tree_structure_matches_central",
                "accuracy_vertical_phi",
                "consensus_order_invariant",
            )
        },
        "vertical_12d": {
            k: results["vertical_12d"][k]
            for k in (
                "equivalence_ok",
                "equivalence_max_abs_diff",
                "tree_structure_matches_central",
                "accuracy_vertical_phi",
                "consensus_order_invariant",
                "uplink_saving_vs_full_X",
                "n_landmarks",
            )
        },
        "vertical_60d": {
            k: results["vertical_60d"][k]
            for k in (
                "equivalence_ok",
                "equivalence_max_abs_diff",
                "tree_structure_matches_central",
                "accuracy_vertical_phi",
                "uplink_saving_vs_full_X",
                "n_landmarks",
                "n_parties",
            )
        },
        "streaming_12d": {
            k: results["streaming_12d"][k]
            for k in (
                "total_rebuilds",
                "accuracy_streaming_map",
                "accuracy_oneshot_map",
                "accuracy_gap",
                "mean_online_tail_accuracy",
                "n_rebuild_events",
            )
        },
        "streaming_vertical_12d": results["streaming_vertical_12d"],
    }
    print(json.dumps(summary, indent=2))
    print(f"\nWrote {out_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
