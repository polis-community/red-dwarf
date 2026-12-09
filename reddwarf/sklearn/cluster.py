from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClusterMixin, TransformerMixin
from sklearn.cluster import KMeans, kmeans_plusplus
from sklearn.metrics import silhouette_score
from sklearn.utils.validation import check_array, check_random_state

from reddwarf.sklearn.model_selection import GridSearchNonCV

InitStrategy = Literal["k-means++", "random", "polis"]
VALID_INIT_STRATEGIES: list[str] = ["k-means++", "random", "polis"]


def _to_range(r) -> range:
    """
    Creates an inclusive range from a list, tuple, or int.

    Examples:
        _to_range(2) # [2]
        _to_range([2, 5]) # [2, 3, 4, 5]
        _to_range((2, 5)) # [2, 3, 4, 5]
    """
    if isinstance(r, int):
        start = end = r
    elif isinstance(r, (tuple, list)) and len(r) == 2:
        start, end = r
    else:
        raise ValueError("Expected int or a 2-element tuple/list")

    return range(start, end + 1)  # inclusive


class PolisKMeans(KMeans):
    """
    A modified version of scikit-learn's KMeans that allows partial initialization
    with user-supplied cluster centers and custom fallback strategies.

    This subclass extends `sklearn.cluster.KMeans` with additional features
    around centroid initialization. Outside the behavior documented, it retains
    all other parameters and behavior from the base KMeans implementation.

    Parameters
    ----------

    init : {'k-means++', 'random', 'polis'}, default='k-means++'
        Strategy to initialize any missing cluster centers if `init_centers` is
        not fully specified. The strategies are:

        - 'k-means++': Smart centroid initialization (same as scikit-learn default)
        - 'random': Random selection of initial centers from the data (same as scikit-learn)
        - 'polis': Selects the first unique data points in `X` as initial centers.
            - This strategy is deterministic for any stable set of `X`, while
            determinism in the other strategies depends on `random_state`.

        !!! note
            Unlike `KMeans` parent class, we prevent passing `ndarray` args
            here, and expect `init_centers` to handle that use-case.

    init_centers : ndarray of shape (n_clusters, n_features), optional
        Initial cluster centers to use. May contain fewer (or more) than `n_clusters`:

        - If more, the extras will be trimmed
        - If fewer, the remaining will be filled using the `init` strategy

    Attributes
    ----------

    init_centers_used_ : ndarray of shape (n_clusters, n_features)
        The full array of initial cluster centers actually used to initialize the algorithm,
        including both `init_centers` and any centers generated from the `init` strategy.

    See Also
    --------

    `sklearn.cluster.KMeans` : Original implementation with full parameter list.
    """

    def __init__(
        self,
        n_clusters=8,
        init: InitStrategy = "k-means++",
        init_centers: ArrayLike | None = None,
        n_init="auto",
        max_iter=300,
        tol=1e-4,
        verbose=0,
        random_state=None,
        copy_x=True,
        algorithm="lloyd",
    ):
        super().__init__(
            n_clusters=n_clusters,
            init=init,  # will override via set_params, with our center selection logic below
            n_init=n_init,
            max_iter=max_iter,
            tol=tol,
            verbose=verbose,
            random_state=random_state,
            copy_x=copy_x,
            algorithm=algorithm,
        )
        self._init_strategy = init
        self.init_centers = init_centers
        self.init_centers_used_ = None

    def _generate_centers(
        self, X, x_squared_norms, n_to_generate, random_state
    ) -> np.ndarray:
        if not isinstance(self._init_strategy, str):
            raise ValueError("Internal error: _strategy must be a string.")

        if self._init_strategy == "k-means++":
            centers, _ = kmeans_plusplus(
                X,
                n_clusters=n_to_generate,
                random_state=random_state,
                x_squared_norms=x_squared_norms,
            )
        elif self._init_strategy == "random":
            indices = random_state.choice(X.shape[0], n_to_generate, replace=False)
            centers = X[indices]
        elif self._init_strategy == "polis":
            unique_X = np.unique(X, axis=0)
            if len(unique_X) < n_to_generate:
                raise ValueError("Not enough unique rows in X for 'polis' strategy.")
            centers = unique_X[:n_to_generate]
        else:
            raise ValueError(
                f"Unsupported init strategy: {self._init_strategy!r}. "
                f"Valid options are: {VALID_INIT_STRATEGIES}"
            )
        return centers

    def fit(self, X, y=None, sample_weight=None):
        X = check_array(X, accept_sparse="csr", dtype=[np.float64, np.float32])
        random_state = check_random_state(self.random_state)
        x_squared_norms = np.sum(X**2, axis=1)

        # Determine init_centers_used_
        if self.init_centers is not None:
            init_array = np.array(self.init_centers)
            if init_array.ndim != 2 or init_array.shape[1] != X.shape[1]:
                raise ValueError("init_centers must be of shape (n, n_features)")

            n_given = init_array.shape[0]
            if n_given > self.n_clusters:
                init_array = init_array[: self.n_clusters]
            elif n_given < self.n_clusters:
                needed = self.n_clusters - n_given
                extra = self._generate_centers(X, x_squared_norms, needed, random_state)
                init_array = np.vstack([init_array, extra])
            self.init_centers_used_ = init_array.copy()
        else:
            self.init_centers_used_ = self._generate_centers(
                X, x_squared_norms, self.n_clusters, random_state
            )

        # Override the init param passed to sklearn with actual centers.
        # We take control of the initialization strategy (`k-means++`, `random`,
        # `polis`, etc) in our own code.
        super().set_params(init=self.init_centers_used_)
        return super().fit(X, y=y, sample_weight=sample_weight)


class PolisKMeansDownsampler(BaseEstimator, TransformerMixin):
    """
    A transformer that fits PolisKMeans and returns cluster centers as downsampled data.

    This supports mimicking "base clusters" from the Polis platform and enables
    use in sklearn pipelines where intermediate steps implement both fit and transform.

    To cluster groups from base clusters the way Polis does, use
    `PolisBaseClusteredKMeans` instead.

    Parameters
    ----------
    n_clusters : int, default=100
        Number of clusters to form
    random_state : int, RandomState instance or None, default=None
        Random state for reproducible results
    init : {'k-means++', 'random', 'polis'}, default='k-means++'
        Initialization strategy
    init_centers : array-like of shape (n_clusters, n_features), optional
        Initial cluster centers
    """

    def __init__(
        self,
        n_clusters: int = 100,
        random_state: int | None = None,
        init: InitStrategy = "k-means++",
        init_centers: ArrayLike | None = None,
    ):
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.init = init
        self.init_centers = init_centers
        self.kmeans_ = None

    def fit(self, X, y=None) -> "PolisKMeansDownsampler":
        self.kmeans_ = PolisKMeans(
            n_clusters=self.n_clusters,
            random_state=self.random_state,
            init=self.init,
            init_centers=self.init_centers,
        )
        self.kmeans_.fit(X)
        return self

    def transform(self, X, y=None) -> np.ndarray | None:
        return self.kmeans_.cluster_centers_ if self.kmeans_ else None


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


class PolisBaseClusteredKMeans(ClusterMixin, BaseEstimator):
    """
    Two-stage k-means that mirrors how Polis finds opinion groups.

    Polis first compresses participants into up to 100 "base clusters", then
    clusters the base-cluster centers (weighted by member count) into groups,
    picking the group count by silhouette score on the base-cluster centers.
    Each participant takes the group of its base cluster.

    For inputs with no more distinct points than `n_base_clusters`, each
    distinct point is its own base cluster.

    Not reproduced: Polis warm-starts both stages from the previous run, and
    smooths group-count changes across runs.

    See: https://github.com/compdemocracy/polis/blob/edge/math/src/polismath/math/conversation.clj

    Parameters
    ----------
    n_base_clusters : int, default=100
        Maximum number of base clusters.
    k_bounds : list of int, default=[2, 5]
        Range of group counts to search [min_k, max_k]. As in Polis, max_k is
        further capped at `2 + n_base // 12` unless min_k == max_k.
    init : {'k-means++', 'random', 'polis'}, default='polis'
        Initialization strategy for both stages. 'polis' runs both stages with
        `PolisClojureKMeans`, which matches Polis' Clojure k-means from a cold
        start; the others use scikit-learn's k-means via `PolisKMeans`.
    init_centers : array-like, optional
        Initial guesses for group centers.
    base_init_centers : array-like, optional
        Initial guesses for base-cluster centers, e.g. from a previous run's
        base clusters.
    random_state : int, optional
        Random state for reproducible results.

    Attributes
    ----------
    labels_ : ndarray of shape (n_samples,)
        Group label for each sample.
    cluster_centers_ : ndarray of shape (best_k_, n_features)
        Group centers.
    base_labels_ : ndarray of shape (n_samples,)
        Base-cluster index for each sample, in `0..n_base-1` with no gaps.
    base_cluster_centers_ : ndarray of shape (n_base, n_features)
        Mean of each base cluster's members.
    base_counts_ : ndarray of shape (n_base,)
        Member count of each base cluster.
    base_group_labels_ : ndarray of shape (n_base,)
        Group label for each base cluster.
    best_k_ : int
        Selected group count.
    best_score_ : float
        Silhouette score on base-cluster centers for `best_k_`, or -1 when undefined.
    group_estimator_ : PolisClojureKMeans or PolisKMeans
        The fitted group-level estimator: `PolisClojureKMeans` when
        `init='polis'`, otherwise `PolisKMeans`.
    """

    def __init__(
        self,
        n_base_clusters: int = 100,
        k_bounds: list[int] | None = None,
        init: InitStrategy = "polis",
        init_centers: ArrayLike | None = None,
        base_init_centers: ArrayLike | None = None,
        random_state: int | None = None,
    ):
        self.n_base_clusters = n_base_clusters
        self.k_bounds = k_bounds
        self.init = init
        self.init_centers = init_centers
        self.base_init_centers = base_init_centers
        self.random_state = random_state

    def _fit_base(self, X: NDArray) -> None:
        unique_X, unique_labels = np.unique(X, axis=0, return_inverse=True)
        unique_labels = unique_labels.reshape(-1)

        if len(unique_X) <= self.n_base_clusters:
            base_labels = unique_labels
        else:
            if self.init == "polis":
                base_estimator = PolisClojureKMeans(
                    n_clusters=self.n_base_clusters,
                    init_centers=self.base_init_centers,
                    max_iter=100,  # conversation.clj's :max-iters for base clusters.
                )
            else:
                base_estimator = PolisKMeans(
                    n_clusters=self.n_base_clusters,
                    init=self.init,
                    init_centers=self.base_init_centers,
                    random_state=self.random_state,
                )
            base_labels = base_estimator.fit(X).labels_
            # Drop any empty clusters so ids have no gaps.
            _, base_labels = np.unique(base_labels, return_inverse=True)
            base_labels = base_labels.reshape(-1)

        n_base = int(base_labels.max()) + 1
        self.base_labels_ = base_labels
        self.base_counts_ = np.bincount(base_labels, minlength=n_base)
        # Member means, summed in input order as Polis does.
        self.base_cluster_centers_ = np.array(
            [_core_matrix_mean(X[base_labels == b]) for b in range(n_base)]
        )

    def fit(self, X, y=None) -> "PolisBaseClusteredKMeans":
        X = check_array(X)
        self._fit_base(X)
        centers = self.base_cluster_centers_
        n_base = len(centers)

        min_k, max_k = self.k_bounds or [2, 5]
        if min_k < max_k:
            # Polis' max-k-fn.
            max_k = max(min_k, min(max_k, 2 + n_base // 12))
        max_k = min(max_k, n_base)

        best = None
        for k in range(min_k, max_k + 1):
            if self.init == "polis":
                estimator = PolisClojureKMeans(
                    n_clusters=k, init_centers=self.init_centers
                )
            else:
                estimator = PolisKMeans(
                    n_clusters=k,
                    init=self.init,
                    init_centers=self.init_centers,
                    random_state=self.random_state,
                )
            estimator = estimator.fit(centers, sample_weight=self.base_counts_)
            # Plain silhouette over base centers, as in Polis: singleton
            # clusters score 0 rather than disqualifying k.
            n_labels = len(np.unique(estimator.labels_))
            score = (
                float(silhouette_score(centers, estimator.labels_))
                if 2 <= n_labels < n_base
                else -1.0
            )
            if best is None or score > best[0]:
                best = (score, k, estimator)

        if best is None:
            raise ValueError(
                f"No group count to try: k_bounds={self.k_bounds}, n_base={n_base}"
            )

        self.best_score_, self.best_k_, self.group_estimator_ = best
        self.base_group_labels_ = self.group_estimator_.labels_
        self.labels_ = self.base_group_labels_[self.base_labels_]
        self.cluster_centers_ = self.group_estimator_.cluster_centers_
        return self


class BestPolisKMeans(BaseEstimator):
    """
    A clusterer that automatically finds optimal k-means clustering using silhouette scores.

    This class provides a scikit-learn-like interface while handling k-selection
    internally using grid search and silhouette scoring.

    Parameters
    ----------
    k_bounds : list of int, default=[2, 5]
        Range of k values to search [min_k, max_k]
    init : {'k-means++', 'random', 'polis'}, default='polis'
        Initialization strategy
    init_centers : array-like, optional
        Initial cluster centers
    random_state : int, optional
        Random state for reproducible results

    Attributes
    ----------
    best_estimator_ : PolisKMeans
        The best fitted estimator
    best_k_ : int
        The optimal number of clusters found
    best_score_ : float
        The best silhouette score achieved
    """

    def __init__(
        self,
        k_bounds: list[int] | None = None,
        init: InitStrategy = "polis",
        init_centers: ArrayLike | None = None,
        random_state: int | None = None,
    ):
        self.k_bounds = k_bounds or [2, 5]
        self.init = init
        self.init_centers = init_centers
        self.random_state = random_state
        self.best_estimator_ = None
        self.best_k_ = None
        self.best_score_ = None

    def fit(self, X: NDArray) -> "BestPolisKMeans":
        """Fit the clusterer and find optimal number of clusters using silhouette scores."""
        param_grid = {
            "n_clusters": _to_range(self.k_bounds),
        }

        def scoring_function(estimator, X_data):
            labels = estimator.fit_predict(X_data)
            return silhouette_score(X_data, labels)

        search = GridSearchNonCV(
            param_grid=param_grid,
            scoring=scoring_function,
            estimator=PolisKMeans(
                init=self.init,
                init_centers=self.init_centers,
                random_state=self.random_state,
            ),
        )

        search.fit(X)

        self.best_k_ = search.best_params_["n_clusters"]
        self.best_score_ = search.best_score_
        self.best_estimator_ = search.best_estimator_

        return self

    def fit_predict(self, X: NDArray, y=None, **kwargs) -> np.ndarray | None:
        """Fit the clusterer and return cluster labels."""
        self.fit(X)
        return (
            self.best_estimator_.labels_ if self.best_estimator_ is not None else None
        )
