"""
K-means exactly as Polis' Clojure `polismath.math.clusters/kmeans` computes it,
down to the floating-point details that decide ties on real data.
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.utils.validation import check_array


def _first_distinct_rows(X: NDArray) -> NDArray:
    """Distinct rows of X in order of first appearance, like Polis' init-clusters."""
    _, first_index = np.unique(X, axis=0, return_index=True)
    return X[np.sort(first_index)]


def _clojure_long_hash(x: int) -> int:
    """Clojure's `(hash x)` for a Long (Murmur3 hashLong), as an unsigned 32-bit int."""
    mask = 0xFFFFFFFF

    def rotl(v, r):
        return ((v << r) | (v >> (32 - r))) & mask

    def mix_k1(k):
        return (rotl((k * 0xCC9E2D51) & mask, 15) * 0x1B873593) & mask

    def mix_h1(h, k):
        return (rotl(h ^ k, 13) * 5 + 0xE6546B64) & mask

    if x == 0:
        return 0
    h = mix_h1(mix_h1(0, mix_k1(x & mask)), mix_k1((x >> 32) & mask))
    h ^= 8
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & mask
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & mask
    return h ^ (h >> 16)


def _clojure_map_order(ids: list[int]) -> list[int]:
    """
    Iteration order of `(into {} ...)` keyed by `ids`, inserted in order: insertion
    order for up to 8 keys (an array map), hash-trie order beyond that.
    """
    if len(ids) <= 8:
        return list(ids)
    return sorted(
        ids,
        key=lambda i: tuple((_clojure_long_hash(i) >> s) & 31 for s in range(0, 32, 5)),
    )


def _vectorz_distances(X: NDArray, centers: NDArray) -> NDArray:
    """
    vectorz's `AVector.distance`: sqrt(|x|² + |c|² - 2 c·x), summed left to right.
    Unlike sqrt(Σ(x-c)²), it can round nearby points to 0, or below 0 (giving NaN).
    """

    def squared_sums(A):
        total = np.zeros(len(A))
        for j in range(A.shape[1]):
            total = total + A[:, j] * A[:, j]
        return total

    dot = np.zeros((len(X), len(centers)))
    for j in range(X.shape[1]):
        dot = dot + X[:, j][:, None] * centers[:, j][None, :]
    with np.errstate(invalid="ignore"):
        return np.sqrt(
            (squared_sums(X)[:, None] + squared_sums(centers)[None, :]) - 2.0 * dot
        )


def _clojure_min_key(distances: NDArray, order: list[int]) -> NDArray:
    """
    Per row, the column Clojure's `(apply min-key f cols)` picks: the first two
    compare with `<`, later ones replace on `<=` (so ties go to the later column).
    NaN never wins a comparison.
    """
    best = np.full(len(distances), order[0])
    if len(order) == 1:
        return best
    kx, ky = distances[:, order[0]], distances[:, order[1]]
    keep_first = kx < ky
    best = np.where(keep_first, order[0], order[1])
    best_d = np.where(keep_first, kx, ky)
    for c in order[2:]:
        dc = distances[:, c]
        take = dc <= best_d
        best = np.where(take, c, best)
        best_d = np.where(take, dc, best_d)
    return best


def _core_matrix_mean(rows: NDArray, weights: NDArray | None = None) -> NDArray:
    """
    Polis' `weighted-mean` via core.matrix: rows summed in order then scaled by
    1.0/n. With weights, rows are first scaled by weight then by n/Σw, where
    Clojure converts that ratio to a double through 16 significant digits.
    """
    n = len(rows)
    if weights is not None:
        total = int(np.sum(weights))
        if n % total == 0:
            ratio = float(n // total)
        else:
            from decimal import Context, Decimal

            ratio = float(Context(prec=16).divide(Decimal(n), Decimal(total)))
        rows = (rows * weights[:, None]) * ratio
    return np.cumsum(rows, axis=0)[-1] * (1.0 / n)


class PolisClojureKMeans(ClusterMixin, BaseEstimator):
    """
    K-means exactly as Polis' Clojure `polismath.math.clusters/kmeans` computes
    it from a cold start, down to floating-point details that decide ties on
    real data.

    Differs from scikit-learn's k-means:

    - Starts from `init_centers`, then the first distinct rows of `X` in input
      order, taking the first `n_clusters` (Polis' `init-clusters`).
    - A cluster that loses all its members is dropped, not relocated, so fewer
      than `n_clusters` clusters can come back.
    - Stops when every center (paired in sorted order) moves less than 0.01, or
      after `max_iter` further steps.
    - Distances, tie-breaking and means follow vectorz, Clojure's `min-key` and
      core.matrix (see the helpers above).

    Parameters
    ----------
    n_clusters : int, default=8
        Maximum number of clusters.
    init_centers : array-like of shape (n, n_features), optional
        Initial centers to use before the first distinct rows of `X`.
    max_iter : int, default=20
        Polis' `max-iters`: 100 for base clusters, 20 (the default) for groups.

    Attributes
    ----------
    labels_ : ndarray of shape (n_samples,)
        Cluster index for each sample, in `0..n-1` with no gaps, ordered by
        initial center (Polis' cluster id).
    cluster_centers_ : ndarray of shape (n, n_features)
        (Weighted) mean of each cluster's members.
    n_iter_ : int
        Number of assignment steps run.
    """

    labels_: NDArray
    cluster_centers_: NDArray
    n_iter_: int

    def __init__(
        self,
        n_clusters: int = 8,
        init_centers: ArrayLike | None = None,
        max_iter: int = 20,
    ):
        self.n_clusters = n_clusters
        self.init_centers = init_centers
        self.max_iter = max_iter

    def fit(self, X, y=None, sample_weight=None) -> "PolisClojureKMeans":
        X = check_array(X, dtype=np.float64)
        weights = None if sample_weight is None else np.asarray(sample_weight)
        given = (
            np.empty((0, X.shape[1]))
            if self.init_centers is None
            else np.asarray(self.init_centers, dtype=np.float64)
        )
        centers = np.vstack([given, _first_distinct_rows(X)])[: self.n_clusters]
        ids = list(range(len(centers)))  # Polis cluster ids, by row of `centers`.
        order = list(ids)  # Insertion order of the cluster map.

        iters_left = self.max_iter
        n_iter = 0
        while True:
            # cluster-step: assign each point to the closest center, drop empty
            # clusters, recenter on the mean of members.
            order = _clojure_map_order(order)
            rows_in_order = [ids.index(i) for i in order]
            assigned = _clojure_min_key(_vectorz_distances(X, centers), rows_in_order)
            kept = [r for r in rows_in_order if np.any(assigned == r)]
            new_centers = np.array(
                [
                    _core_matrix_mean(
                        X[assigned == r],
                        None if weights is None else weights[assigned == r],
                    )
                    for r in kept
                ]
            )
            n_iter += 1
            converged = iters_left == 0 or self._same_clustering(centers, new_centers)
            labels = np.array([ids[r] for r in assigned])
            order = [ids[r] for r in kept]
            ids, centers = order, new_centers
            if converged:
                break
            iters_left -= 1

        # Compact ids to 0..n-1, keeping id order.
        by_id = np.argsort(ids)
        _, compact = np.unique(labels, return_inverse=True)
        self.labels_ = compact.reshape(-1)
        self.cluster_centers_ = centers[by_id]
        self.n_iter_ = n_iter
        return self

    @staticmethod
    def _same_clustering(a: NDArray, b: NDArray, threshold: float = 0.01) -> bool:
        """Polis' same-clustering?: pair centers in sorted order (zip truncates)."""

        def by_rows(centers):
            return centers[np.lexsort(centers.T[::-1])]

        a, b = by_rows(a), by_rows(b)
        n = min(len(a), len(b))
        return bool(np.all(np.linalg.norm(a[:n] - b[:n], axis=1) < threshold))
