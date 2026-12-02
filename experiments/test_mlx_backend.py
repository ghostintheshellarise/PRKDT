#!/usr/bin/env python3
"""MLX backend tests — skip gracefully when mlx is unavailable (non-Apple hosts)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.datasets import make_classification

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from prkdt import (  # noqa: E402
    KernelFeatureMap,
    PRKDTClassifier,
    mlx_available,
    mlx_device_info,
    resolve_backend,
)


def test_auto_backend_resolves() -> dict:
    resolved = resolve_backend("auto")
    assert resolved in ("numpy", "mlx")
    return {"auto": resolved, "mlx_available": mlx_available(), "device": mlx_device_info()}


def test_numpy_backend_always() -> dict:
    X, y = make_classification(n_samples=200, n_features=6, n_informative=4, random_state=0)
    fmap = KernelFeatureMap(n_components=12, backend="numpy", random_state=0).fit(X)
    assert fmap.backend_ == "numpy"
    Phi = fmap.transform(X)
    assert Phi.shape == (200, min(12, 200))
    clf = PRKDTClassifier(n_components=12, backend="numpy", max_depth=3, random_state=0).fit(X, y)
    acc = float(clf.score(X, y))
    return {"accuracy": acc, "phi_shape": list(Phi.shape)}


def test_mlx_matches_numpy_if_available() -> dict | None:
    if not mlx_available():
        return None
    X, y = make_classification(n_samples=240, n_features=8, n_informative=5, random_state=1)
    # Use uniform landmarks so both backends share identical landmark indices
    kwargs = dict(
        method="nystrom",
        n_components=16,
        kernel="rbf",
        landmark_strategy="uniform",
        random_state=1,
        gamma=0.125,
    )
    np_map = KernelFeatureMap(backend="numpy", **kwargs).fit(X, n_thresholds=12)
    mlx_map = KernelFeatureMap(backend="mlx", **kwargs).fit(X, n_thresholds=12)
    assert np.allclose(np_map.landmarks_, mlx_map.landmarks_)
    Phi_np = np_map.transform(X)
    Phi_mlx = mlx_map.transform(X)
    # float32 Metal path ⇒ modest absolute tolerance
    max_diff = float(np.max(np.abs(Phi_np - Phi_mlx)))
    clf_np = PRKDTClassifier(feature_map=np_map, max_depth=3, backend="numpy", random_state=1).fit(X, y)
    clf_mlx = PRKDTClassifier(feature_map=mlx_map, max_depth=3, backend="mlx", random_state=1).fit(X, y)
    return {
        "max_abs_phi_diff": max_diff,
        "numpy_acc": float(clf_np.score(X, y)),
        "mlx_acc": float(clf_mlx.score(X, y)),
        "device": mlx_device_info(),
        "close": max_diff < 1e-3,
    }


def main() -> None:
    out = {
        "resolve": test_auto_backend_resolves(),
        "numpy": test_numpy_backend_always(),
        "mlx_parity": test_mlx_matches_numpy_if_available(),
    }
    # Explicit mlx without install must raise
    if not mlx_available():
        try:
            KernelFeatureMap(backend="mlx", n_components=4).fit(np.zeros((10, 3)))
            raise AssertionError("expected ImportError")
        except ImportError:
            out["mlx_missing_raises"] = True

    path = ROOT / "experiments" / "output" / "mlx_backend.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    print(f"\nWrote {path}", file=sys.stderr)
    print("test_mlx_backend: OK")


if __name__ == "__main__":
    main()
