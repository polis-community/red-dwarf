"""Polis-style base clustering: participants into base clusters, then groups."""

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.metrics import silhouette_score
from sklearn.utils.validation import check_array

from reddwarf.sklearn.cluster._kmeans import InitStrategy, PolisKMeans
from reddwarf.sklearn.cluster._kmeans_clojure import (
    PolisClojureKMeans,
    _core_matrix_mean,
)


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
