"""MLX (Apple Silicon / Metal) kernels and Nyström ops for PRKDT.

Hot paths accelerated on unified memory / Metal:
- RBF / linear / polynomial / Laplacian Gram matrices
- Nyström ``K^{-1/2}`` via ``mx.linalg.eigh``
- Batch embedding transforms (Nyström + RFF)
- Farthest-point landmark distance updates

Tree growth stays on NumPy (irregular control flow). Embeddings are computed
on MLX then converted for CART; prediction re-embeds on MLX.
"""

from __future__ import annotations

import numpy as np

try:
    import mlx.core as mx
except ImportError as exc:  # pragma: no cover
    raise ImportError("mlx is required for prkdt.backends.mlx_ops") from exc


def as_mx(x, dtype=mx.float32):
    if isinstance(x, mx.array):
        return x if x.dtype == dtype else x.astype(dtype)
    return mx.array(np.asarray(x, dtype=np.float32), dtype=dtype)


def to_numpy(x) -> np.ndarray:
    if isinstance(x, np.ndarray):
        return np.asarray(x, dtype=np.float64)
    mx.eval(x)
    return np.array(x, dtype=np.float64)


def rbf_kernel(X, Y, gamma: float):
    X2 = mx.sum(X * X, axis=1, keepdims=True)
    Y2 = mx.sum(Y * Y, axis=1, keepdims=True).T
    d2 = mx.maximum(X2 + Y2 - 2.0 * (X @ Y.T), 0.0)
    return mx.exp((-float(gamma)) * d2)


def linear_kernel(X, Y, gamma: float = 1.0):
    return float(gamma) * (X @ Y.T)


def polynomial_kernel(X, Y, gamma: float, degree: int = 2):
    return (float(gamma) * (X @ Y.T) + 1.0) ** int(degree)


def laplacian_kernel(X, Y, gamma: float):
    diff = mx.abs(X[:, None, :] - Y[None, :, :])
    return mx.exp((-float(gamma)) * mx.sum(diff, axis=2))


def kernel_gram(X, Y, kernel: str, gamma: float, degree: int = 2):
    if kernel == "rbf":
        out = rbf_kernel(X, Y, gamma)
    elif kernel == "linear":
        out = linear_kernel(X, Y, gamma)
    elif kernel == "polynomial":
        out = polynomial_kernel(X, Y, gamma, degree)
    elif kernel == "laplacian":
        out = laplacian_kernel(X, Y, gamma)
    else:
        raise ValueError(f"Unsupported kernel for MLX backend: {kernel}")
    mx.eval(out)
    return out


def nystrom_whitener(K_mm, eps: float = 1e-10):
    """W = K_mm^{-1/2} using symmetric eigendecomposition.

    Eigen-decomposition runs on the CPU stream for numerical robustness;
    subsequent matmuls follow the default (Metal) device on Apple Silicon.
    """
    w, v = mx.linalg.eigh(K_mm, stream=mx.cpu)
    w = mx.maximum(w, eps)
    inv_sqrt = 1.0 / mx.sqrt(w)
    W = (v * inv_sqrt) @ v.T
    mx.eval(W)
    return W


def nystrom_transform(X, landmarks, W, kernel: str, gamma: float, degree: int = 2):
    K_nm = kernel_gram(X, landmarks, kernel, gamma, degree)
    Phi = K_nm @ W
    mx.eval(Phi)
    return Phi


def rff_transform(X, W, b):
    D = W.shape[0]
    proj = X @ W.T + b
    Phi = mx.sqrt(2.0 / float(D)) * mx.cos(proj)
    mx.eval(Phi)
    return Phi


def sqdist_to_point(X, point):
    diff = X - point
    return mx.sum(diff * diff, axis=1)


def farthest_point_sample(X_np: np.ndarray, m: int, random_state: int = 0) -> np.ndarray:
    """Farthest-point sampling with MLX distance updates; returns NumPy indices."""
    n = X_np.shape[0]
    rng = np.random.default_rng(random_state)
    if m >= n:
        return rng.choice(n, size=m, replace=False)

    X = as_mx(X_np)
    first = int(rng.integers(0, n))
    chosen = [first]
    dmin = sqdist_to_point(X, X[first])
    mx.eval(dmin)
    for _ in range(1, m):
        nxt = int(np.argmax(to_numpy(dmin)))
        chosen.append(nxt)
        dnew = sqdist_to_point(X, X[nxt])
        dmin = mx.minimum(dmin, dnew)
        mx.eval(dmin)
    return np.asarray(chosen, dtype=int)


def fit_nystrom_map(
    X_ref: np.ndarray,
    *,
    n_components: int,
    kernel: str,
    gamma: float,
    degree: int,
    landmark_strategy: str,
    random_state: int,
    n_thresholds: int,
) -> dict:
    """Fit landmarks + W + candidate grid; returns NumPy arrays for sklearn interop."""
    X_ref = np.asarray(X_ref, dtype=np.float64)
    m = min(n_components, X_ref.shape[0])
    rng = np.random.default_rng(random_state)

    if landmark_strategy == "farthest":
        idx = farthest_point_sample(X_ref, m, random_state=random_state)
    else:
        idx = rng.choice(X_ref.shape[0], size=m, replace=False)

    landmarks_np = X_ref[idx]
    landmarks = as_mx(landmarks_np)
    K_mm = kernel_gram(landmarks, landmarks, kernel, gamma, degree)
    W = nystrom_whitener(K_mm)
    Phi = nystrom_transform(as_mx(X_ref), landmarks, W, kernel, gamma, degree)
    Phi_np = to_numpy(Phi)
    qs = np.linspace(0.05, 0.95, n_thresholds)
    candidate_grid = np.quantile(Phi_np, qs, axis=0).T
    return {
        "landmarks": landmarks_np,
        "nystrom_W": to_numpy(W),
        "candidate_grid": candidate_grid,
        "Phi_ref": Phi_np,
        "landmark_indices": idx,
    }


def fit_rff_map(
    X_ref: np.ndarray,
    *,
    n_components: int,
    gamma: float,
    random_state: int,
    n_thresholds: int,
) -> dict:
    X_ref = np.asarray(X_ref, dtype=np.float64)
    m = min(n_components, max(X_ref.shape[0], n_components))
    rng = np.random.default_rng(random_state)
    d = X_ref.shape[1]
    W_np = rng.normal(0.0, np.sqrt(2.0 * gamma), size=(m, d)).astype(np.float32)
    b_np = rng.uniform(0.0, 2.0 * np.pi, size=m).astype(np.float32)
    Phi = rff_transform(as_mx(X_ref), as_mx(W_np), as_mx(b_np))
    Phi_np = to_numpy(Phi)
    qs = np.linspace(0.05, 0.95, n_thresholds)
    candidate_grid = np.quantile(Phi_np, qs, axis=0).T
    return {
        "rff_W": W_np.astype(np.float64),
        "rff_b": b_np.astype(np.float64),
        "candidate_grid": candidate_grid,
        "Phi_ref": Phi_np,
    }


def transform_nystrom(
    X: np.ndarray,
    landmarks: np.ndarray,
    W: np.ndarray,
    kernel: str,
    gamma: float,
    degree: int = 2,
) -> np.ndarray:
    Phi = nystrom_transform(as_mx(X), as_mx(landmarks), as_mx(W), kernel, gamma, degree)
    return to_numpy(Phi)


def transform_rff(X: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
    return to_numpy(rff_transform(as_mx(X), as_mx(W), as_mx(b)))


def product_combine_numpy(grams: list) -> np.ndarray:
    """Hadamard product of party Gram matrices via MLX, returned as NumPy."""
    out = as_mx(grams[0])
    for g in grams[1:]:
        out = out * as_mx(g)
    mx.eval(out)
    return to_numpy(out)
