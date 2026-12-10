import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.datasets import make_blobs

from reddwarf.sklearn.base_clusters import PolisBaseClusteredKMeans
from tests.helpers import assert_matches_polis_clojure


class TestPolisBaseClusteredKMeans:
    @pytest.fixture
    def blobs(self):
        X, _ = make_blobs(
            n_samples=300, centers=3, n_features=2, cluster_std=0.5, random_state=0
        )
        return X

    def test_base_and_group_labels_are_consistent(self, blobs):
        est = PolisBaseClusteredKMeans(random_state=0).fit(blobs)

        n_base = len(est.base_cluster_centers_)
        assert n_base == 100
        assert len(est.labels_) == len(blobs)
        # Every base id is used, with no gaps.
        assert_array_equal(np.unique(est.base_labels_), np.arange(n_base))
        assert est.base_counts_.sum() == len(blobs)
        assert len(est.base_group_labels_) == n_base
        # Each participant takes its base cluster's group.
        assert_array_equal(est.labels_, est.base_group_labels_[est.base_labels_])
        # Base centers are the means of their members.
        for bid in range(n_base):
            assert_allclose(
                est.base_cluster_centers_[bid],
                blobs[est.base_labels_ == bid].mean(axis=0),
            )

    def test_finds_obvious_groups(self, blobs):
        est = PolisBaseClusteredKMeans(random_state=0).fit(blobs)
        assert est.best_k_ == 3
        assert len(est.cluster_centers_) == 3

    def test_is_deterministic(self, blobs):
        a = PolisBaseClusteredKMeans(random_state=0).fit(blobs)
        b = PolisBaseClusteredKMeans(random_state=0).fit(blobs)
        assert_array_equal(a.labels_, b.labels_)
        assert_array_equal(a.base_labels_, b.base_labels_)

    def test_few_distinct_points_become_their_own_base_clusters(self):
        X = np.array([[0.0, 0.0], [0.0, 0.0], [0.1, 0.0], [5.0, 5.0], [5.1, 5.0]])
        est = PolisBaseClusteredKMeans(k_bounds=[2, 2], random_state=0).fit(X)

        assert len(est.base_cluster_centers_) == 4
        assert_array_equal(est.base_counts_, [2, 1, 1, 1])
        assert est.labels_[0] == est.labels_[1] == est.labels_[2]
        assert est.labels_[3] == est.labels_[4] != est.labels_[0]

    def test_max_k_is_capped_like_polis(self):
        # 24 distinct points -> 24 base clusters -> max k of 2 + 24 // 12 = 4.
        X, _ = make_blobs(n_samples=24, centers=6, n_features=2, random_state=0)
        est = PolisBaseClusteredKMeans(k_bounds=[2, 5], random_state=0).fit(X)
        assert est.best_k_ <= 4

    def test_forced_k_is_not_capped(self):
        X, _ = make_blobs(n_samples=24, centers=6, n_features=2, random_state=0)
        est = PolisBaseClusteredKMeans(k_bounds=[5, 5], random_state=0).fit(X)
        assert est.best_k_ == 5

    def test_group_step_is_weighted_by_base_counts(self):
        # Base clusters at 0 (1 member), 4 (50 members) and 10 (1 member).
        # 0 and 4 form a group whose center is pulled toward the heavier 4.
        X = np.array([[0.0, 0.0]] + [[4.0, 0.0]] * 50 + [[10.0, 0.0]])
        est = PolisBaseClusteredKMeans(
            k_bounds=[2, 2], init_centers=[[0.0, 0.0], [10.0, 0.0]], random_state=0
        ).fit(X)
        assert_array_equal(est.base_counts_, [1, 50, 1])
        assert_allclose(sorted(est.cluster_centers_[:, 0]), [200 / 51, 10.0])


def test_polis_base_clustered_kmeans_matches_polis_clojure():
    """
    Compare against Polis' Clojure clustering run from a cold start on the same
    projections, for a conversation where a base cluster empties and nearby points
    tie. See tests/fixtures/polis-clojure-cold-clustering/README.md; the
    real-data tests (tests/real_data/) run this for more conversations.
    """
    import json

    fixture_dir = "tests/fixtures/polis-clojure-cold-clustering"
    with open(f"{fixture_dir}/projections.json") as f:
        projections = json.load(f)
    with open(f"{fixture_dir}/clojure-output.json") as f:
        expected = json.load(f)

    for convo_id, inputs in projections.items():
        assert_matches_polis_clojure(inputs["pids"], inputs["xy"], expected[convo_id])
