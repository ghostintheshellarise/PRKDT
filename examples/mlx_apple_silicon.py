#!/usr/bin/env python3
"""Apple Silicon demo: fit PRKDT with the MLX (Metal) backend and time it.

Run on a Mac with Apple Silicon:
    pip install 'prkdt[mlx]'   # or: pip install mlx
    python examples/mlx_apple_silicon.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from prkdt import PRKDTClassifier, mlx_available, mlx_device_info  # noqa: E402


def bench(backend: str, Xtr, ytr, Xte, yte) -> dict:
    t0 = time.perf_counter()
    clf = PRKDTClassifier(
        n_components=48,
        max_depth=5,
        backend=backend,  # type: ignore[arg-type]
        random_state=0,
    ).fit(Xtr, ytr)
    fit_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    proba = clf.predict_proba(Xte)
    pred_s = time.perf_counter() - t1
    return {
        "backend": backend,
        "fit_seconds": fit_s,
        "predict_proba_seconds": pred_s,
        "accuracy": float(np.mean(clf.predict(Xte) == yte)),
        "proba_shape": list(proba.shape),
        "map_backend": getattr(clf.feature_map_, "backend_", None),
    }


def main() -> None:
    print("mlx_available:", mlx_available())
    print("device:", mlx_device_info())
    X, y = make_classification(
        n_samples=4000, n_features=40, n_informative=20, n_redundant=5, random_state=0
    )
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)

    results = [bench("numpy", Xtr, ytr, Xte, yte)]
    if mlx_available():
        results.append(bench("mlx", Xtr, ytr, Xte, yte))
        speedup = results[0]["fit_seconds"] / max(results[1]["fit_seconds"], 1e-9)
        print(f"fit speedup (numpy/mlx): {speedup:.2f}x")
    else:
        print("Install mlx on Apple Silicon to benchmark Metal: pip install mlx")

    for r in results:
        print(r)


if __name__ == "__main__":
    main()
