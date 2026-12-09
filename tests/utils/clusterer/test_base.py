import numpy as np
import pytest
from hdbscan import HDBSCAN

from reddwarf.utils.clusterer.base import run_clusterer
from tests.fixtures import polis_convo_data


@pytest.mark.parametrize("polis_convo_data", ["medium"], indirect=True)
def test_run_clusterer_hdbscan(polis_convo_data):
    fixture = polis_convo_data

    X_math_data = np.asarray(
        [
            fixture.math_data["base-clusters"]["x"],
            fixture.math_data["base-clusters"]["y"],
        ]
    ).transpose()

    clusterer_model = run_clusterer(
        X_participants_clusterable=X_math_data,
        clusterer="hdbscan",
        random_state=42,
    )

    assert isinstance(clusterer_model, HDBSCAN)
    assert hasattr(clusterer_model, "labels_")

    n_samples = X_math_data.shape[0]
    assert len(clusterer_model.labels_) == n_samples

    # Ensure at least some are clustered.
    label_counts = dict(zip(*np.unique(clusterer_model.labels_, return_counts=True)))
    assert label_counts[-1] < len(clusterer_model.labels_)


@pytest.mark.parametrize("polis_convo_data", ["small"], indirect=True)
def test_run_clusterer_unknown(polis_convo_data):
    fixture = polis_convo_data

    X_math_data = np.asarray(
        [
            fixture.math_data["base-clusters"]["x"],
            fixture.math_data["base-clusters"]["y"],
        ]
    ).transpose()

    with pytest.raises(NotImplementedError):
        run_clusterer(
            X_participants_clusterable=X_math_data,
            clusterer="unknown",  # ty: ignore[invalid-argument-type]
            random_state=42,
        )


def test_run_clusterer_kmeans_warns_that_clusterer_kwargs_are_ignored():
    X = np.random.default_rng(0).normal(size=(20, 2))

    with pytest.warns(UserWarning, match="ignored for the kmeans clusterer"):
        run_clusterer(
            X_participants_clusterable=X,
            clusterer="kmeans",
            random_state=0,
            min_cluster_size=5,
        )


def test_run_clusterer_kmeans_without_clusterer_kwargs_does_not_warn(recwarn):
    X = np.random.default_rng(0).normal(size=(20, 2))

    run_clusterer(X_participants_clusterable=X, clusterer="kmeans", random_state=0)

    assert not [w for w in recwarn if "clusterer_kwargs" in str(w.message)]
