"""Vertical federated kernel landmarks (feature-sharded parties).

Each party holds the *same sample IDs* but a disjoint feature slice. For
product kernels (RBF, Laplacian) the global Gram factors as

    K(x, y) = ∏_p K_p(x^{(p)}, y^{(p)})

so parties never share raw features — only local kernel values (or local
squared-distance contributions for landmark selection). The coordinator
forms the Hadamard product, builds the shared Nyström map, and runs the
usual partition-resistant tree protocol on φ(x).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np

from .kernel_map import KERNELS, KernelFeatureMap, KernelName


CombineMode = Literal["product", "sum"]


@dataclass
class VerticalParty:
    """One feature-holding party in a vertically partitioned setup."""

    party_id: str
    feature_indices: np.ndarray  # columns this party owns (global indexing)
    X_local: np.ndarray  # shape (n_samples, n_local_features), row-aligned
    gamma: Optional[float] = None
    kernel: KernelName = "rbf"
    degree: int = 2

    # fitted / runtime state
    landmarks_local_: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    gamma_: Optional[float] = field(default=None, init=False, repr=False)
    landmark_ids_: Optional[np.ndarray] = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.feature_indices = np.asarray(self.feature_indices, dtype=int)
        self.X_local = np.asarray(self.X_local, dtype=float)
        if self.X_local.ndim != 2:
            raise ValueError("X_local must be 2-D")
        if self.X_local.shape[1] != len(self.feature_indices):
            raise ValueError("feature_indices length must match X_local columns")

    @property
    def n_samples(self) -> int:
        return self.X_local.shape[0]

    def _resolve_gamma(self) -> float:
        if self.gamma is not None:
            return float(self.gamma)
        # Per-party default: 1 / n_local_features (product of RBFs ≈ global RBF
        # when parties use a *shared* gamma; coordinator may override).
        return 1.0 / max(self.X_local.shape[1], 1)

    def set_landmarks(self, landmark_ids: np.ndarray, gamma: Optional[float] = None) -> None:
        landmark_ids = np.asarray(landmark_ids, dtype=int)
        self.landmark_ids_ = landmark_ids
        self.landmarks_local_ = self.X_local[landmark_ids]
        self.gamma_ = float(gamma) if gamma is not None else self._resolve_gamma()

    def local_gram_mm(self) -> np.ndarray:
        """K_mm^{(p)} among this party's landmark slices."""
        assert self.landmarks_local_ is not None and self.gamma_ is not None
        return self._kernel(self.landmarks_local_, self.landmarks_local_)

    def local_gram_nm(self, rows: Optional[np.ndarray] = None) -> np.ndarray:
        """K_nm^{(p)} between (subset of) samples and landmarks."""
        assert self.landmarks_local_ is not None and self.gamma_ is not None
        X = self.X_local if rows is None else self.X_local[np.asarray(rows, dtype=int)]
        return self._kernel(X, self.landmarks_local_)

    def local_sqdist_to_ids(self, ids: Sequence[int]) -> np.ndarray:
        """Per-sample sum of squared distances to each id (for farthest-point)."""
        ids = list(ids)
        # returns shape (n_samples, len(ids))
        out = np.zeros((self.n_samples, len(ids)), dtype=float)
        for j, i in enumerate(ids):
            diff = self.X_local - self.X_local[i]
            out[:, j] = np.sum(diff * diff, axis=1)
        return out

    def local_sqdist_to_landmarks(self) -> np.ndarray:
        assert self.landmarks_local_ is not None
        # (n, m)
        X2 = np.sum(self.X_local * self.X_local, axis=1)[:, None]
        L2 = np.sum(self.landmarks_local_ * self.landmarks_local_, axis=1)[None, :]
        return X2 + L2 - 2.0 * self.X_local @ self.landmarks_local_.T

    def _kernel(self, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        assert self.gamma_ is not None
        fn = KERNELS[self.kernel]
        if self.kernel == "polynomial":
            return fn(X, Y, self.gamma_, self.degree)
        return fn(X, Y, self.gamma_)


@dataclass
class VerticalKernelCoordinator:
    """Coordinator that never sees raw party features — only kernel matrices.

    Workflow
    --------
    1. ``select_landmark_ids`` — federated farthest-point (sum of local d²) or
       uniform sample IDs (shared RNG).
    2. Each party calls ``set_landmarks`` with those IDs.
    3. ``fit_from_parties`` — parties send local K_mm / K_nm; coordinator
       combines (product for RBF/Laplacian, sum for additive kernels) and
       builds Nyström W + candidate grid.
    4. Trees consume the resulting ``KernelFeatureMap`` (or φ directly).
    """

    n_components: int = 24
    combine: CombineMode = "product"
    landmark_strategy: Literal["uniform", "farthest"] = "farthest"
    shared_gamma: Optional[float] = None
    random_state: int = 0
    n_thresholds: int = 16

    feature_map_: Optional[KernelFeatureMap] = field(default=None, init=False)
    landmark_ids_: Optional[np.ndarray] = field(default=None, init=False)
    nystrom_W_: Optional[np.ndarray] = field(default=None, init=False)
    candidate_grid_: Optional[np.ndarray] = field(default=None, init=False)
    Phi_ref_: Optional[np.ndarray] = field(default=None, init=False)
    party_ids_: List[str] = field(default_factory=list, init=False)

    def select_landmark_ids(
        self, parties: Sequence[VerticalParty], n_samples: Optional[int] = None
    ) -> np.ndarray:
        """Pick shared sample IDs as landmarks without assembling features."""
        if not parties:
            raise ValueError("need at least one party")
        n = parties[0].n_samples
        if any(p.n_samples != n for p in parties):
            raise ValueError("all parties must be row-aligned (same n_samples)")
        if n_samples is not None and n_samples != n:
            raise ValueError("n_samples mismatch")
        m = min(self.n_components, n)
        rng = np.random.default_rng(self.random_state)

        if self.landmark_strategy == "uniform" or m >= n:
            ids = rng.choice(n, size=m, replace=False)
        else:
            first = int(rng.integers(0, n))
            chosen = [first]
            # Federated farthest-point: d²_global = Σ_p d²_local
            dmin = np.zeros(n, dtype=float)
            for p in parties:
                dmin += p.local_sqdist_to_ids([first])[:, 0]
            for _ in range(1, m):
                nxt = int(np.argmax(dmin))
                chosen.append(nxt)
                dnew = np.zeros(n, dtype=float)
                for p in parties:
                    dnew += p.local_sqdist_to_ids([nxt])[:, 0]
                dmin = np.minimum(dmin, dnew)
            ids = np.asarray(chosen, dtype=int)

        self.landmark_ids_ = ids
        return ids

    def fit_from_parties(
        self,
        parties: Sequence[VerticalParty],
        landmark_ids: Optional[np.ndarray] = None,
        kernel: KernelName = "rbf",
    ) -> KernelFeatureMap:
        """Combine party Grams → shared Nyström KernelFeatureMap."""
        if landmark_ids is None:
            landmark_ids = self.select_landmark_ids(parties)
        else:
            landmark_ids = np.asarray(landmark_ids, dtype=int)
            self.landmark_ids_ = landmark_ids

        # Shared gamma: if unset, use 1 / total features across parties
        n_features_total = sum(p.X_local.shape[1] for p in parties)
        gamma = self.shared_gamma if self.shared_gamma is not None else 1.0 / max(n_features_total, 1)

        for p in parties:
            # Product RBF with shared γ: each party uses the *same* γ so
            # ∏ exp(-γ ||Δx_p||²) = exp(-γ ||Δx||²).
            p.kernel = kernel
            p.set_landmarks(landmark_ids, gamma=gamma)

        # Combine K_mm
        grams_mm = [p.local_gram_mm() for p in parties]
        K_mm = self._combine(grams_mm)
        eigvals, eigvecs = np.linalg.eigh(K_mm)
        eigvals = np.clip(eigvals, 1e-10, None)
        W = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T
        self.nystrom_W_ = W

        # Combine K_nm and embed reference (= all aligned rows)
        grams_nm = [p.local_gram_nm() for p in parties]
        K_nm = self._combine(grams_nm)
        Phi = K_nm @ W
        self.Phi_ref_ = Phi

        qs = np.linspace(0.05, 0.95, self.n_thresholds)
        self.candidate_grid_ = np.quantile(Phi, qs, axis=0).T
        self.party_ids_ = [p.party_id for p in parties]

        # Materialize a KernelFeatureMap-compatible object for tree APIs.
        # Landmarks are *virtual* (feature-sharded); transform goes through
        # the coordinator. We still populate candidate_grid_ for trees.
        fmap = KernelFeatureMap(
            method="nystrom",
            n_components=len(landmark_ids),
            kernel=kernel,
            gamma=gamma,
            landmark_strategy=self.landmark_strategy,
            random_state=self.random_state,
        )
        fmap.gamma_ = gamma
        fmap.n_features_in_ = n_features_total
        fmap.nystrom_W_ = W
        fmap.candidate_grid_ = self.candidate_grid_
        # Store a placeholder landmarks matrix for API completeness; vertical
        # transform must use transform_parties / transform_combined.
        fmap.landmarks_ = np.zeros((len(landmark_ids), n_features_total))
        self.feature_map_ = fmap
        return fmap

    def transform_parties(
        self, parties: Sequence[VerticalParty], rows: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Embed rows using only party-local kernel columns."""
        if self.nystrom_W_ is None:
            raise RuntimeError("call fit_from_parties first")
        grams = [p.local_gram_nm(rows=rows) for p in parties]
        K_nm = self._combine(grams)
        return K_nm @ self.nystrom_W_

    def transform_from_local_grams(self, local_grams_nm: Sequence[np.ndarray]) -> np.ndarray:
        """Coordinator-side transform given already-computed party K_nm slices."""
        if self.nystrom_W_ is None:
            raise RuntimeError("call fit_from_parties first")
        return self._combine(list(local_grams_nm)) @ self.nystrom_W_

    def _combine(self, mats: List[np.ndarray]) -> np.ndarray:
        if not mats:
            raise ValueError("empty kernel list")
        # Optional MLX acceleration for large product combines on Apple Silicon
        if self.combine == "product" and len(mats) >= 2:
            try:
                from .backends import mlx_available

                if mlx_available() and mats[0].size >= 256:
                    from .backends.mlx_ops import product_combine_numpy

                    return product_combine_numpy(mats)
            except Exception:
                pass
        out = np.ones_like(mats[0]) if self.combine == "product" else np.zeros_like(mats[0])
        for M in mats:
            if M.shape != out.shape:
                raise ValueError(f"kernel shape mismatch: {M.shape} vs {out.shape}")
            if self.combine == "product":
                out = out * M
            else:
                out = out + M
        return out


def shard_features_vertically(
    X: np.ndarray,
    n_parties: int = 2,
    party_prefix: str = "P",
    kernel: KernelName = "rbf",
    random_state: int = 0,
) -> List[VerticalParty]:
    """Utility: split columns across parties (contiguous blocks by default)."""
    X = np.asarray(X, dtype=float)
    d = X.shape[1]
    if n_parties < 1 or n_parties > d:
        raise ValueError("n_parties must be in [1, n_features]")
    # Contiguous blocks keep demos deterministic; shuffle columns optionally
    rng = np.random.default_rng(random_state)
    order = np.arange(d)
    # Keep contiguous for interpretability in demos
    _ = rng  # reserved for future random column assignment
    splits = np.array_split(order, n_parties)
    parties: List[VerticalParty] = []
    for i, cols in enumerate(splits):
        parties.append(
            VerticalParty(
                party_id=f"{party_prefix}{i}",
                feature_indices=cols,
                X_local=X[:, cols],
                kernel=kernel,
            )
        )
    return parties


def assemble_from_parties(parties: Sequence[VerticalParty]) -> np.ndarray:
    """Debug helper: reconstruct full X from party slices (violates FL privacy)."""
    n = parties[0].n_samples
    d = int(max(int(p.feature_indices.max()) for p in parties) + 1)
    X = np.zeros((n, d), dtype=float)
    for p in parties:
        X[:, p.feature_indices] = p.X_local
    return X


@dataclass
class VerticalFLSession:
    """End-to-end vertical FL session: landmarks → φ → consensus-ready map."""

    coordinator: VerticalKernelCoordinator
    parties: List[VerticalParty]
    labels: Optional[np.ndarray] = None  # held by active party
    active_party_id: Optional[str] = None

    def fit(self, kernel: KernelName = "rbf") -> KernelFeatureMap:
        return self.coordinator.fit_from_parties(self.parties, kernel=kernel)

    def transform(self, rows: Optional[np.ndarray] = None) -> np.ndarray:
        return self.coordinator.transform_parties(self.parties, rows=rows)

    def party_kernel_payload(self, party_id: str, rows: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
        """What a party would send to the coordinator (no raw features)."""
        party = next(p for p in self.parties if p.party_id == party_id)
        return {
            "K_mm": party.local_gram_mm(),
            "K_nm": party.local_gram_nm(rows=rows),
        }

    def materialize_central_map(self, X_full: np.ndarray) -> KernelFeatureMap:
        """Offline check only: attach assembled landmark rows so fmap.transform(X) works.

        Does not change the federated φ; useful to verify product-kernel equivalence
        against a centralized Nyström map on the same landmark IDs.
        """
        fmap = self.coordinator.feature_map_
        if fmap is None or self.coordinator.landmark_ids_ is None:
            raise RuntimeError("fit the session first")
        fmap.landmarks_ = np.asarray(X_full, dtype=float)[self.coordinator.landmark_ids_]
        return fmap


def vertical_equals_central(
    X: np.ndarray,
    n_parties: int = 3,
    n_components: int = 16,
    random_state: int = 0,
    atol: float = 1e-6,
) -> dict:
    """Sanity check: product of party RBFs matches centralized RBF Nyström φ."""
    parties = shard_features_vertically(X, n_parties=n_parties, random_state=random_state)
    coord = VerticalKernelCoordinator(
        n_components=n_components,
        combine="product",
        landmark_strategy="farthest",
        shared_gamma=1.0 / max(X.shape[1], 1),
        random_state=random_state,
    )
    session = VerticalFLSession(coordinator=coord, parties=parties)
    fmap_v = session.fit(kernel="rbf")
    Phi_v = session.transform()

    ids = coord.landmark_ids_
    assert ids is not None
    fmap_c = KernelFeatureMap(
        method="nystrom",
        n_components=len(ids),
        kernel="rbf",
        gamma=coord.shared_gamma,
        landmark_strategy="uniform",
        random_state=random_state,
    )
    # Force the same landmarks / gamma, then build W the same way
    fmap_c.backend_ = "numpy"
    fmap_c.n_features_in_ = X.shape[1]
    fmap_c.gamma_ = coord.shared_gamma if coord.shared_gamma is not None else 1.0 / X.shape[1]
    fmap_c.landmarks_ = X[ids]
    K_mm = fmap_c._kernel(fmap_c.landmarks_, fmap_c.landmarks_)
    eigvals, eigvecs = np.linalg.eigh(K_mm)
    eigvals = np.clip(eigvals, 1e-10, None)
    fmap_c.nystrom_W_ = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T
    fmap_c.candidate_grid_ = fmap_v.candidate_grid_
    Phi_c = fmap_c.transform(X)

    max_abs = float(np.max(np.abs(Phi_v - Phi_c)))
    return {
        "max_abs_diff": max_abs,
        "equivalent": max_abs <= atol,
        "n_parties": n_parties,
        "n_landmarks": int(len(ids)),
    }
