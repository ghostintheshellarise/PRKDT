#!/usr/bin/env python3
"""Tests for sklearn-style estimators and conformal coverage."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.base import clone, is_classifier, is_regressor
from sklearn.datasets import make_classification, make_regression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from prkdt import PRKDTClassifier, PRKDTRegressor  # noqa: E402


def test_sklearn_api_classifier() -> dict:
    X, y = make_classification(
        n_samples=400, n_features=8, n_informative=5, n_redundant=1, random_state=0
    )
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
    clf = PRKDTClassifier(n_components=16, max_depth=4, random_state=0)
    assert is_classifier(clf)
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)
    proba = clf.predict_proba(Xte)
    assert pred.shape == yte.shape
    assert proba.shape == (len(yte), len(clf.classes_))
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)
    # clone / get_params
    cloned = clone(clf)
    assert cloned.get_params()["n_components"] == 16
    # pipeline
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("prkdt", PRKDTClassifier(n_components=12, max_depth=3, random_state=1)),
        ]
    )
    pipe.fit(Xtr, ytr)
    pipe_acc = float(pipe.score(Xte, yte))
    return {"accuracy": float(clf.score(Xte, yte)), "pipeline_accuracy": pipe_acc}


def test_sklearn_api_regressor() -> dict:
    X, y = make_regression(n_samples=350, n_features=6, noise=8.0, random_state=1)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=1)
    reg = PRKDTRegressor(n_components=16, max_depth=4, random_state=1)
    assert is_regressor(reg)
    reg.fit(Xtr, ytr)
    pred = reg.predict(Xte)
    assert pred.shape == yte.shape
    return {"r2": float(reg.score(Xte, yte))}


def test_conformal_classifier_coverage(alpha: float = 0.1) -> dict:
    X, y = make_classification(
        n_samples=600, n_features=10, n_informative=6, n_classes=3, n_clusters_per_class=1, random_state=2
    )
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=2, stratify=y)
    results = {}
    for method in ("aps", "threshold"):
        clf = PRKDTClassifier(
            n_components=20,
            max_depth=4,
            conformal=True,
            conformal_method=method,
            conformal_size=0.25,
            alpha=alpha,
            random_state=2,
        )
        clf.fit(Xtr, ytr)
        sets = clf.predict_set(Xte)
        covered = [yte[i] in sets[i] for i in range(len(yte))]
        coverage = float(np.mean(covered))
        avg_size = float(np.mean([len(s) for s in sets]))
        proba = clf.predict_proba(Xte)
        assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)
        results[method] = {
            "empirical_coverage": coverage,
            "target_coverage": 1.0 - alpha,
            "avg_set_size": avg_size,
            "qhat": float(clf.conformal_.qhat_),
        }
    return results


def test_conformal_regressor_coverage(alpha: float = 0.1) -> dict:
    X, y = make_regression(n_samples=500, n_features=8, noise=10.0, random_state=3)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=3)
    reg = PRKDTRegressor(
        n_components=20,
        max_depth=4,
        conformal=True,
        conformal_size=0.25,
        alpha=alpha,
        random_state=3,
    )
    reg.fit(Xtr, ytr)
    intervals = reg.predict_interval(Xte)
    covered = (yte >= intervals[:, 0]) & (yte <= intervals[:, 1])
    return {
        "empirical_coverage": float(np.mean(covered)),
        "target_coverage": 1.0 - alpha,
        "mean_width": float(np.mean(intervals[:, 1] - intervals[:, 0])),
        "qhat": float(reg.conformal_.qhat_),
        "r2": float(reg.score(Xte, yte)),
    }


def main() -> None:
    out = {
        "classifier_api": test_sklearn_api_classifier(),
        "regressor_api": test_sklearn_api_regressor(),
        "conformal_classifier": test_conformal_classifier_coverage(),
        "conformal_regressor": test_conformal_regressor_coverage(),
    }
    # Soft coverage checks (finite sample — allow slack)
    for method, r in out["conformal_classifier"].items():
        assert r["empirical_coverage"] >= 0.75, (method, r)
    assert out["conformal_regressor"]["empirical_coverage"] >= 0.75

    path = ROOT / "experiments" / "output" / "sklearn_conformal.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    print(f"\nWrote {path}", file=sys.stderr)
    print("test_sklearn_conformal: OK")


if __name__ == "__main__":
    main()
