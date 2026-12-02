# Partition-Resistant Kernel Decision Tree (PRKDT)

A hybrid decision tree that stays stable across data partitions by combining:

1. **Kernel trick** — a shared Nyström or Random Fourier Feature map
2. **Fixed candidate thresholds** — quantiles of the reference embedding, not local midpoints
3. **Deterministic tie-breaking** — lexicographic `(feature, threshold)`
4. **Reference-gain blending** — optional prior from a shared reference set
5. **Anchored / Consensus modes** — *bit-identical* trees across shards
6. **Vertical FL landmarks** — feature-sharded product kernels (no raw feature sharing)
7. **Streaming landmark updates** — reservoir / farthest-point refresh with periodic Nyström rebuilds
8. **scikit-learn estimators** — `PRKDTClassifier` / `PRKDTRegressor` with optional **split conformal** calibration
9. **Apple Silicon / MLX** — Metal-accelerated Gram, Nyström, and RFF transforms (`backend="mlx"`)

## Why vanilla trees change with partitions

CART proposes split thresholds from midpoints between sorted unique values **in the local sample**. Shuffle or shard the data and both the candidate set and impurity ranking drift, so the grown tree changes.

## How the kernel helps

Fit a `KernelFeatureMap` once on a **reference set** (full data, a public sketch, or shared landmarks). Every partition then embeds into the **same** φ(x) and only evaluates the **same** candidate grid.

| Mode | Identical across partitions? | When to use |
|------|------------------------------|-------------|
| `PartitionResistantKernelTree` (local) | No — more stable than CART | Single-node / privacy-local growth |
| `PartitionResistantKernelTree` + `reference_gain_weight` | Usually no, higher agreement | Soft coordination via shared sketch |
| `AnchoredKernelTree` | **Yes** (frozen topology) | Shared reference labels available |
| `ConsensusKernelTree` | **Yes** (aggregated histograms) | Federated / sharded training |
| `VerticalKernelCoordinator` | Same φ as centralized RBF | Feature-sharded parties |
| `StreamingLandmarkMap` | Shared evolving φ | Online / batch streams |

## Quick start (scikit-learn API)

```python
from sklearn.datasets import make_moons, make_regression
from sklearn.model_selection import train_test_split
from prkdt import PRKDTClassifier, PRKDTRegressor

X, y = make_moons(n_samples=500, noise=0.2, random_state=0)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0)

clf = PRKDTClassifier(
    n_components=24, max_depth=4, conformal=True,
    conformal_method="aps",  # or "threshold"
    alpha=0.1,
    backend="auto",  # "mlx" on Apple Silicon when installed, else NumPy
    random_state=0,
).fit(Xtr, ytr)

proba = clf.predict_proba(Xte)       # conformal-calibrated probabilities
sets = clf.predict_set(Xte)         # label sets with ≈90% coverage
pred = clf.predict(Xte)

Xr, yr = make_regression(n_samples=400, n_features=6, noise=8.0, random_state=0)
reg = PRKDTRegressor(n_components=20, conformal=True, alpha=0.1, random_state=0).fit(Xr, yr)
intervals = reg.predict_interval(Xr)  # shape (n, 2)
```

Works in `sklearn.pipeline.Pipeline` via the usual `fit` / `predict` / `get_params` / `clone` surface.

## Apple Silicon (MLX)

On Macs with Apple Silicon, install the optional MLX extra and set `backend="mlx"` (or leave `backend="auto"`):

```bash
pip install "prkdt[mlx]"
# or: pip install mlx
python examples/mlx_apple_silicon.py
```

```python
from prkdt import KernelFeatureMap, PRKDTClassifier, mlx_available, mlx_device_info

print(mlx_available(), mlx_device_info())

fmap = KernelFeatureMap(n_components=48, backend="mlx", random_state=0).fit(X)
clf = PRKDTClassifier(feature_map=fmap, backend="mlx", max_depth=5).fit(X, y)
```

What runs on Metal / unified memory:
- RBF / Laplacian / linear / polynomial Gram matrices
- Nyström whitening (`eigh` on CPU stream for stability, matmuls on GPU)
- RFF projections and farthest-point landmark distances
- Vertical FL Hadamard combines for larger Grams

CART tree growth stays on NumPy (irregular control flow); embeddings are the dominant cost and are what MLX accelerates.

### Low-level / federated API

```python
from prkdt import KernelFeatureMap, PartitionResistantKernelTree, AnchoredKernelTree, ConsensusKernelTree

fmap = KernelFeatureMap(method="nystrom", n_components=24, random_state=0).fit(X)
tree = PartitionResistantKernelTree(feature_map=fmap, max_depth=4).fit(X[:250], y[:250])
anchored = AnchoredKernelTree(feature_map=fmap, max_depth=4).fit_reference(X, y)
consensus = ConsensusKernelTree(feature_map=fmap, max_depth=4).fit_partitions(
    [(X[:250], y[:250]), (X[250:], y[250:])]
)
```

## Vertical FL (feature-sharded landmarks)

Parties share **sample IDs** but hold disjoint feature columns. For RBF/Laplacian,

```
K(x, y) = ∏_p K_p(x^{(p)}, y^{(p)})
```

so each party sends only local Gram blocks. The coordinator Hadamard-products them, builds Nyström W, and trees train on φ via `fit_phi` (raw features never leave the party).

```python
from prkdt import (
    VerticalKernelCoordinator, VerticalFLSession,
    shard_features_vertically, PartitionResistantKernelTree,
)

parties = shard_features_vertically(X, n_parties=3)
coord = VerticalKernelCoordinator(
    n_components=16, combine="product",
    shared_gamma=1.0 / X.shape[1], random_state=0,
)
session = VerticalFLSession(coordinator=coord, parties=parties, labels=y)
fmap = session.fit(kernel="rbf")
Phi = session.transform()  # built from party K_nm only
tree = PartitionResistantKernelTree(feature_map=fmap, max_depth=4).fit_phi(Phi, y)
```

Federated farthest-point landmark selection sums each party’s local squared distances — equivalent to global Euclidean farthest-point without assembling X.

## Streaming landmark updates

```python
from prkdt import StreamingLandmarkMap, StreamingVerticalLandmarks

stream = StreamingLandmarkMap(
    n_components=24, policy="hybrid", rebuild_every=6, random_state=0,
)
for batch in batches:
    stream.partial_fit(batch)
fmap = stream.feature_map  # refreshed W + quantile candidate grid

# Vertical: stream row IDs, rebuild party map when reservoir says so
vstream = StreamingVerticalLandmarks(n_components=16, rebuild_every=4)
ids, rebuilt = vstream.partial_fit_ids(new_row_ids)
if rebuilt:
    coord.fit_from_parties(parties, landmark_ids=ids)
```

Policies: `reservoir` (uniform online sample), `farthest` (coverage repair), `hybrid` (both). Candidate thresholds track an exponential reservoir quantile sketch so the fixed-grid protocol stays alive as landmarks move.

## Experiments

```bash
python experiments/partition_stability.py
python experiments/vertical_streaming.py
python experiments/test_sklearn_conformal.py
python experiments/test_mlx_backend.py
python experiments/smoke_test.py
```

Vertical checks include product-kernel ≡ centralized Nyström (max abs diff ~1e-14) and tree structure match. Streaming checks online rebuild accuracy vs one-shot map. Conformal tests report empirical coverage vs `1 - α`. MLX tests skip parity checks on non-Apple hosts.

## Layout

```
prkdt/
  backends/       # NumPy / MLX (Apple Silicon) compute backends
  estimators.py   # PRKDTClassifier / PRKDTRegressor (sklearn API)
  conformal.py    # split conformal sets / intervals + calibrated proba
  kernel_map.py   # Nyström + RFF shared embeddings
  tree.py         # PartitionResistantKernelTree (+ fit_phi / predict_proba)
  consensus.py    # ConsensusKernelTree (+ fit_phi_partitions)
  anchored.py     # frozen topology
  vertical.py     # feature-sharded parties + coordinator
  streaming.py    # StreamingLandmarkMap + StreamingVerticalLandmarks
  similarity.py   # structure signatures
examples/
  mlx_apple_silicon.py
experiments/
  partition_stability.py
  vertical_streaming.py
  test_sklearn_conformal.py
  test_mlx_backend.py
  smoke_test.py
```

## Design notes

| Goal | Mechanism |
|------|-----------|
| Same feature space everywhere | Shared landmarks / fixed RFF seed |
| Same candidate splits | Reference / sketch quantiles on φ(x) |
| Exact identity across row shards | Consensus histogram aggregation |
| Feature privacy (vertical FL) | Product kernel of party Grams |
| Evolving data | Reservoir/farthest landmarks + periodic W rebuild |

Kernel choice matters for accuracy; partition *resistance* comes from the shared map + fixed grid. Vertical FL preserves that protocol without centralizing features; streaming keeps the protocol current without a full restart.
