"""Fixed kernel feature maps (Nyström + Random Fourier Features).

Landmarks / random features are chosen once and reused across every data
partition so the embedding itself does not drift with local samples.

Set ``backend="mlx"`` (or ``"auto"`` on Apple Silicon with ``mlx`` installed)
to run Gram / Nyström / RFF transforms on Metal via the MLX framework.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

import numpy as np

from .backends import BackendName, resolve_backend


KernelName = Literal["rbf", "laplacian", "linear", "polynomial"]
MethodName = Literal["nystrom", "rff"]


def _rbf(X: np.ndarray, Y: np.ndarray, gamma: float) -> np.ndarray:
    X2 = np.sum(X * X, axis=1)[:, None]
    Y2 = np.sum(Y * Y, axis=1)[None, :]
    return np.exp(-gamma * (X2 + Y2 - 2.0 * X @ Y.T))


def _laplacian(X: np.ndarray, Y: np.ndarray, gamma: float) -> np.ndarray:
    diff = np.abs(X[:, None, :] - Y[None, :, :])
    return np.exp(-gamma * diff.sum(axis=2))


def _linear(X: np.ndarray, Y: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    return gamma * (X @ Y.T)


def _polynomial(X: np.ndarray, Y: np.ndarray, gamma: float, degree: int = 2) -> np.ndarray:
    return (gamma * (X @ Y.T) + 1.0) ** degree


KERNELS = {
    "rbf": _rbf,
    "laplacian": _laplacian,
    "linear": _linear,
    "polynomial": _polynomial,
}


@dataclass
class KernelFeatureMap:
    """Shared kernel embedding used by every partition.

    Parameters
    ----------
    method:
        ``nystrom`` — landmark Nyström map (exact for the chosen landmarks).
        ``rff`` — Random Fourier Features (RBF only); fixed seed → fixed map.
    n_components:
        Output dimensionality / landmark count.
    kernel:
        Kernel family for Nyström. RFF always uses RBF.
    gamma:
        Kernel bandwidth. ``None`` → ``1 / n_features``.
    landmark_strategy:
        How to pick landmarks from a *reference* set (full data or a sketch):
        ``uniform`` or farthest-point.
    backend:
        ``numpy`` (default portable), ``mlx`` (Apple Silicon / Metal), or
        ``auto`` (MLX when importable).
    random_state:
        Controls landmark / RFF sampling. Must be shared across partitions.
    """

    method: MethodName = "nystrom"
    n_components: int = 32
    kernel: KernelName = "rbf"
    gamma: Optional[float] = None
    landmark_strategy: Literal["uniform", "farthest"] = "farthest"
    degree: int = 2
    backend: BackendName = "auto"
    random_state: int = 0

    # fitted state
    landmarks_: Optional[np.ndarray] = None
    nystrom_W_: Optional[np.ndarray] = None
    rff_W_: Optional[np.ndarray] = None
    rff_b_: Optional[np.ndarray] = None
    gamma_: Optional[float] = None
    n_features_in_: Optional[int] = None
    candidate_grid_: Optional[np.ndarray] = None  # shape (n_components, n_thresholds)
    backend_: Optional[str] = field(default=None, init=False, repr=True)

    def fit(self, X_ref: np.ndarray, n_thresholds: int = 16) -> "KernelFeatureMap":
        """Fit the shared map on a reference set (full data or a public sketch)."""
        X_ref = np.asarray(X_ref, dtype=float)
        if X_ref.ndim != 2:
            raise ValueError("X_ref must be 2-D")
        self.n_features_in_ = X_ref.shape[1]
        self.gamma_ = self.gamma if self.gamma is not None else 1.0 / max(self.n_features_in_, 1)
        self.backend_ = resolve_backend(self.backend)

        if self.backend_ == "mlx":
            return self._fit_mlx(X_ref, n_thresholds=n_thresholds)
        return self._fit_numpy(X_ref, n_thresholds=n_thresholds)

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if self.n_features_in_ is None or self.backend_ is None:
            raise RuntimeError("KernelFeatureMap must be fit before transform")
        if self.backend_ == "mlx":
            return self._transform_mlx(X)
        return self._transform_numpy(X)

    # ------------------------------------------------------------------ numpy

    def _fit_numpy(self, X_ref: np.ndarray, n_thresholds: int) -> "KernelFeatureMap":
        rng = np.random.default_rng(self.random_state)
        m = min(self.n_components, X_ref.shape[0])

        if self.method == "rff":
            if self.kernel != "rbf":
                raise ValueError("RFF currently supports only the RBF kernel")
            self.rff_W_ = rng.normal(0.0, np.sqrt(2.0 * self.gamma_), size=(m, self.n_features_in_))
            self.rff_b_ = rng.uniform(0.0, 2.0 * np.pi, size=m)
            Phi = self._transform_numpy(X_ref)
        else:
            idx = self._select_landmarks(X_ref, m, rng)
            self.landmarks_ = X_ref[idx]
            K_mm = self._kernel_numpy(self.landmarks_, self.landmarks_)
            eigvals, eigvecs = np.linalg.eigh(K_mm)
            eigvals = np.clip(eigvals, 1e-10, None)
            self.nystrom_W_ = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T
            Phi = self._transform_numpy(X_ref)

        qs = np.linspace(0.05, 0.95, n_thresholds)
        self.candidate_grid_ = np.quantile(Phi, qs, axis=0).T
        return self

    def _transform_numpy(self, X: np.ndarray) -> np.ndarray:
        if self.method == "rff":
            assert self.rff_W_ is not None and self.rff_b_ is not None
            proj = X @ self.rff_W_.T + self.rff_b_
            return np.sqrt(2.0 / self.rff_W_.shape[0]) * np.cos(proj)
        assert self.landmarks_ is not None and self.nystrom_W_ is not None
        K_nm = self._kernel_numpy(X, self.landmarks_)
        return K_nm @ self.nystrom_W_

    def _kernel_numpy(self, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        fn = KERNELS[self.kernel]
        if self.kernel == "polynomial":
            return fn(X, Y, self.gamma_, self.degree)
        return fn(X, Y, self.gamma_)

    # Back-compat alias used by vertical FL equivalence helpers
    def _kernel(self, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        return self._kernel_numpy(X, Y)

    def _select_landmarks(self, X: np.ndarray, m: int, rng: np.random.Generator) -> np.ndarray:
        n = X.shape[0]
        if self.landmark_strategy == "uniform" or m >= n:
            return rng.choice(n, size=m, replace=False)
        first = int(rng.integers(0, n))
        chosen = [first]
        dmin = np.sum((X - X[first]) ** 2, axis=1)
        for _ in range(1, m):
            nxt = int(np.argmax(dmin))
            chosen.append(nxt)
            dnew = np.sum((X - X[nxt]) ** 2, axis=1)
            dmin = np.minimum(dmin, dnew)
        return np.asarray(chosen, dtype=int)

    # ------------------------------------------------------------------ mlx

    def _fit_mlx(self, X_ref: np.ndarray, n_thresholds: int) -> "KernelFeatureMap":
        from .backends import mlx_ops

        assert self.gamma_ is not None
        if self.method == "rff":
            if self.kernel != "rbf":
                raise ValueError("RFF currently supports only the RBF kernel")
            out = mlx_ops.fit_rff_map(
                X_ref,
                n_components=self.n_components,
                gamma=self.gamma_,
                random_state=self.random_state,
                n_thresholds=n_thresholds,
            )
            self.rff_W_ = out["rff_W"]
            self.rff_b_ = out["rff_b"]
            self.candidate_grid_ = out["candidate_grid"]
            return self

        out = mlx_ops.fit_nystrom_map(
            X_ref,
            n_components=self.n_components,
            kernel=self.kernel,
            gamma=self.gamma_,
            degree=self.degree,
            landmark_strategy=self.landmark_strategy,
            random_state=self.random_state,
            n_thresholds=n_thresholds,
        )
        self.landmarks_ = out["landmarks"]
        self.nystrom_W_ = out["nystrom_W"]
        self.candidate_grid_ = out["candidate_grid"]
        return self

    def _transform_mlx(self, X: np.ndarray) -> np.ndarray:
        from .backends import mlx_ops

        assert self.gamma_ is not None
        if self.method == "rff":
            assert self.rff_W_ is not None and self.rff_b_ is not None
            return mlx_ops.transform_rff(X, self.rff_W_, self.rff_b_)
        assert self.landmarks_ is not None and self.nystrom_W_ is not None
        return mlx_ops.transform_nystrom(
            X, self.landmarks_, self.nystrom_W_, self.kernel, self.gamma_, self.degree
        )
