"""Streaming landmark updates for partition-resistant kernel maps.

Maintains a reservoir (or farthest-point sketch) of landmarks as batches
arrive. When the landmark set changes enough, rebuilds the Nyström factor W
and refreshes the candidate grid with an exponential moving quantile sketch.

Design goals
------------
- Landmarks stay a *shared protocol* across partitions / parties.
- Updates are incremental: O(batch · m) for reservoir scoring, O(m³) only
  when rebuilding W (triggered by replacement count or drift).
- Compatible with horizontal shards and vertical parties (rebuild uses the
  same KernelFeatureMap / VerticalKernelCoordinator surfaces).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Literal, Optional, Sequence, Tuple

import numpy as np

from .kernel_map import KernelFeatureMap, KernelName, MethodName


UpdatePolicy = Literal["reservoir", "farthest", "hybrid"]


@dataclass
class QuantileSketch:
    """Running quantiles via reservoir of embedded points (lightweight)."""

    capacity: int = 2048
    random_state: int = 0
    values_: Optional[np.ndarray] = field(default=None, init=False)  # (k, d)
    seen_: int = field(default=0, init=False)
    _rng: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.random_state)

    def update(self, Phi: np.ndarray) -> None:
        Phi = np.asarray(Phi, dtype=float)
        if Phi.size == 0:
            return
        if self.values_ is None:
            take = min(self.capacity, len(Phi))
            self.values_ = Phi[:take].copy()
            self.seen_ = len(Phi)
            if len(Phi) > take:
                for row in Phi[take:]:
                    self._accept(row)
            return
        for row in Phi:
            self._accept(row)

    def _accept(self, row: np.ndarray) -> None:
        assert self.values_ is not None
        self.seen_ += 1
        if len(self.values_) < self.capacity:
            self.values_ = np.vstack([self.values_, row])
            return
        # Reservoir replace
        j = self._rng.integers(0, self.seen_)
        if j < self.capacity:
            self.values_[j] = row

    def quantiles(self, qs: np.ndarray) -> np.ndarray:
        if self.values_ is None or len(self.values_) == 0:
            raise RuntimeError("quantile sketch is empty")
        return np.quantile(self.values_, qs, axis=0).T  # (d, n_q)


@dataclass
class StreamingLandmarkMap:
    """Online Nyström map with reservoir / farthest landmark maintenance."""

    n_components: int = 32
    kernel: KernelName = "rbf"
    method: MethodName = "nystrom"
    gamma: Optional[float] = None
    policy: UpdatePolicy = "hybrid"
    rebuild_every: int = 8  # rebuild W after this many landmark replacements
    n_thresholds: int = 16
    random_state: int = 0
    sketch_capacity: int = 2048

    feature_map_: Optional[KernelFeatureMap] = field(default=None, init=False)
    landmarks_: Optional[np.ndarray] = field(default=None, init=False)
    landmark_scores_: Optional[np.ndarray] = field(default=None, init=False)  # usefulness
    n_seen_: int = field(default=0, init=False)
    replacements_since_rebuild_: int = field(default=0, init=False)
    total_rebuilds_: int = field(default=0, init=False)
    history_: List[dict] = field(default_factory=list, init=False)
    _sketch: QuantileSketch = field(init=False, repr=False)
    _rng: np.random.Generator = field(init=False, repr=False)
    _gamma: Optional[float] = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.random_state)
        self._sketch = QuantileSketch(
            capacity=self.sketch_capacity, random_state=self.random_state + 7
        )

    @property
    def feature_map(self) -> KernelFeatureMap:
        if self.feature_map_ is None:
            raise RuntimeError("StreamingLandmarkMap has not seen any data yet")
        return self.feature_map_

    def partial_fit(self, X: np.ndarray, force_rebuild: bool = False) -> "StreamingLandmarkMap":
        """Ingest a batch; maybe replace landmarks; maybe rebuild Nyström W."""
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[0] == 0:
            return self

        if self._gamma is None:
            self._gamma = self.gamma if self.gamma is not None else 1.0 / max(X.shape[1], 1)

        if self.landmarks_ is None:
            self._bootstrap(X)
            return self

        replaced = self._update_landmarks(X)
        self.n_seen_ += len(X)
        self.replacements_since_rebuild_ += replaced

        # Always refresh quantile sketch with current embedding (even stale W —
        # good enough for candidate stability; exact after rebuild).
        Phi = self.transform(X)
        self._sketch.update(Phi)

        if force_rebuild or self.replacements_since_rebuild_ >= self.rebuild_every:
            self._rebuild()
            # Re-embed batch with fresh W for sketch correction
            Phi2 = self.transform(X)
            self._sketch.update(Phi2)
            self._refresh_candidate_grid()

        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return self.feature_map.transform(X)

    def fit_batches(self, batches: Sequence[np.ndarray]) -> "StreamingLandmarkMap":
        for i, batch in enumerate(batches):
            # Force rebuild on last batch so callers always get a fresh map
            self.partial_fit(batch, force_rebuild=(i == len(batches) - 1))
        if self.replacements_since_rebuild_ > 0:
            self._rebuild()
            self._refresh_candidate_grid()
        return self

    # ------------------------------------------------------------------ bootstrap / update

    def _bootstrap(self, X: np.ndarray) -> None:
        m = min(self.n_components, len(X))
        fmap = KernelFeatureMap(
            method=self.method,
            n_components=m,
            kernel=self.kernel,
            gamma=self._gamma,
            landmark_strategy="farthest" if self.policy != "reservoir" else "uniform",
            random_state=self.random_state,
        ).fit(X, n_thresholds=self.n_thresholds)
        self.feature_map_ = fmap
        if fmap.landmarks_ is not None:
            self.landmarks_ = fmap.landmarks_.copy()
        else:
            # RFF has no landmarks; keep a reservoir of raw points for monitoring
            idx = self._rng.choice(len(X), size=m, replace=False)
            self.landmarks_ = X[idx].copy()
        self.landmark_scores_ = np.ones(len(self.landmarks_), dtype=float)
        self.n_seen_ = len(X)
        self._sketch.update(fmap.transform(X))
        self.history_.append(
            {"event": "bootstrap", "n_seen": self.n_seen_, "n_landmarks": len(self.landmarks_)}
        )

    def _update_landmarks(self, X: np.ndarray) -> int:
        assert self.landmarks_ is not None and self.landmark_scores_ is not None
        if self.method == "rff":
            # RFF basis is fixed at bootstrap (shared random features). Optionally
            # refresh the quantile sketch only — no landmark replacement.
            return 0

        replaced = 0
        m = len(self.landmarks_)

        if self.policy in ("reservoir", "hybrid"):
            # Batch reservoir: accept each row into a random landmark slot with p = m / t
            t0 = self.n_seen_
            for i, row in enumerate(X):
                t = t0 + i + 1
                j = int(self._rng.integers(0, t))
                if j < m:
                    self.landmarks_[j] = row
                    self.landmark_scores_[j] = 1.0
                    replaced += 1

        if self.policy in ("farthest", "hybrid"):
            # Coverage repair: swap the most redundant landmark for the batch
            # point farthest from the current landmark set (when it improves coverage).
            dmin = self._min_sqdist(X, self.landmarks_)
            cand_i = int(np.argmax(dmin))
            cand = X[cand_i]
            cand_d = float(dmin[cand_i])
            if cand_d > 0 and m >= 2:
                red = self._redundancy_scores(self.landmarks_)
                victim = int(np.argmin(red))
                others = np.delete(self.landmarks_, victim, axis=0)
                victim_nn = self._min_sqdist(self.landmarks_[victim : victim + 1], others)
                margin = 1.05 if self.policy == "hybrid" else 1.0
                if cand_d > float(victim_nn[0]) * margin:
                    self.landmarks_[victim] = cand
                    self.landmark_scores_[victim] = cand_d
                    replaced += 1

        return replaced

    def _rebuild(self) -> None:
        assert self.landmarks_ is not None and self._gamma is not None
        fmap = self.feature_map_
        assert fmap is not None
        if self.method == "rff":
            # Keep RFF fixed; only bump rebuild counter for bookkeeping
            self.replacements_since_rebuild_ = 0
            self.total_rebuilds_ += 1
            self.history_.append(
                {"event": "rebuild_rff_noop", "n_seen": self.n_seen_, "replacements": 0}
            )
            return

        from .kernel_map import KERNELS

        fn = KERNELS[self.kernel]
        if self.kernel == "polynomial":
            K_mm = fn(self.landmarks_, self.landmarks_, self._gamma, fmap.degree)
        else:
            K_mm = fn(self.landmarks_, self.landmarks_, self._gamma)
        eigvals, eigvecs = np.linalg.eigh(K_mm)
        eigvals = np.clip(eigvals, 1e-10, None)
        W = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T

        fmap.landmarks_ = self.landmarks_.copy()
        fmap.nystrom_W_ = W
        fmap.gamma_ = self._gamma
        fmap.n_features_in_ = self.landmarks_.shape[1]
        fmap.method = "nystrom"
        fmap.kernel = self.kernel

        self.replacements_since_rebuild_ = 0
        self.total_rebuilds_ += 1
        self.history_.append(
            {
                "event": "rebuild",
                "n_seen": self.n_seen_,
                "n_landmarks": len(self.landmarks_),
                "rebuild_index": self.total_rebuilds_,
            }
        )

    def _refresh_candidate_grid(self) -> None:
        qs = np.linspace(0.05, 0.95, self.n_thresholds)
        grid = self._sketch.quantiles(qs)
        assert self.feature_map_ is not None
        self.feature_map_.candidate_grid_ = grid

    @staticmethod
    def _min_sqdist(X: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
        X2 = np.sum(X * X, axis=1)[:, None]
        L2 = np.sum(landmarks * landmarks, axis=1)[None, :]
        d2 = X2 + L2 - 2.0 * X @ landmarks.T
        return np.min(np.maximum(d2, 0.0), axis=1)

    @staticmethod
    def _redundancy_scores(landmarks: np.ndarray) -> np.ndarray:
        """Higher = more unique; lower = redundant. Use distance to nearest other."""
        m = len(landmarks)
        if m <= 1:
            return np.ones(m)
        L2 = np.sum(landmarks * landmarks, axis=1)
        d2 = L2[:, None] + L2[None, :] - 2.0 * landmarks @ landmarks.T
        np.fill_diagonal(d2, np.inf)
        return np.min(np.maximum(d2, 0.0), axis=1)


@dataclass
class StreamingVerticalLandmarks:
    """Streaming landmark IDs for vertical FL (row-aligned parties).

    Maintains a shared list of sample IDs as a reservoir over a stream of
    *row indices* (or new aligned batches appended to each party). When IDs
    change enough, the coordinator re-fits from parties.
    """

    coordinator_kwargs: Optional[dict] = None
    n_components: int = 24
    rebuild_every: int = 8
    random_state: int = 0

    landmark_ids_: Optional[np.ndarray] = field(default=None, init=False)
    n_seen_: int = field(default=0, init=False)
    replacements_: int = field(default=0, init=False)
    total_rebuilds_: int = field(default=0, init=False)
    _rng: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.random_state)
        if self.coordinator_kwargs is None:
            self.coordinator_kwargs = {}

    def bootstrap_ids(self, n_samples: int) -> np.ndarray:
        m = min(self.n_components, n_samples)
        self.landmark_ids_ = self._rng.choice(n_samples, size=m, replace=False)
        self.n_seen_ = n_samples
        return self.landmark_ids_

    def partial_fit_ids(self, new_row_ids: np.ndarray) -> Tuple[np.ndarray, bool]:
        """Reservoir-update landmark IDs given newly observed global row ids.

        Returns (landmark_ids, rebuilt_flag). ``rebuilt_flag`` is True when the
        caller should re-run ``VerticalKernelCoordinator.fit_from_parties``.
        """
        new_row_ids = np.asarray(new_row_ids, dtype=int)
        if self.landmark_ids_ is None:
            # Treat the provided ids as the initial population
            self.landmark_ids_ = new_row_ids[: min(self.n_components, len(new_row_ids))].copy()
            self.n_seen_ = len(new_row_ids)
            return self.landmark_ids_, True

        m = len(self.landmark_ids_)
        replaced = 0
        for i, rid in enumerate(new_row_ids):
            t = self.n_seen_ + i + 1
            j = self._rng.integers(0, t)
            if j < m:
                self.landmark_ids_[j] = int(rid)
                replaced += 1
        self.n_seen_ += len(new_row_ids)
        self.replacements_ += replaced
        rebuilt = False
        if self.replacements_ >= self.rebuild_every:
            self.replacements_ = 0
            self.total_rebuilds_ += 1
            rebuilt = True
        return self.landmark_ids_.copy(), rebuilt
