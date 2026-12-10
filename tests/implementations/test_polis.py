import numpy as np
import pytest
from numpy.testing import assert_array_almost_equal, assert_array_equal
from pandas._testing import assert_dict_equal
from pandas.testing import assert_frame_equal
from sklearn.decomposition import PCA

from reddwarf.data_loader import Loader
from reddwarf.implementations import agora
from reddwarf.implementations.base import AnalysisOutcome
from reddwarf.implementations.polis import run_clustering
from reddwarf.sklearn.base_clusters import PolisBaseClusteredKMeans
from reddwarf.sklearn.cluster import PolisKMeans
from reddwarf.utils.polismath import extract_data_from_polismath
from reddwarf.utils.statements import process_statements
from tests import helpers


# This test will only match polismath for sub-100 participant convos.
# TODO: Investigate why this small convo fails: "r5apwkphpuxxhf9wnfemj"
@pytest.mark.parametrize(
    "polis_convo_data", ["small-no-meta", "small-with-meta"], indirect=True
)
def test_run_clustering_real_data_small(polis_convo_data):
    fixture = polis_convo_data
    math_data = helpers.flip_signs_by_key(
        nested_dict=fixture.math_data,
        keys=[
            "pca.center",
            "pca.comment-projection",
            "base-clusters.x",
            "base-clusters.y",
            "group-clusters[*].center",
        ],
    )

    # We force kmeans to find a specific value because Polis does this for something they call k-smoothing.
    # TODO: Get k-smoothing working, and simulate how k is held back.
    force_group_count = len(math_data["group-clusters"])

    # Transpose base cluster coords into participant_ids
    expected_projected_ptpts = helpers.transform_base_clusters_to_participant_coords(
        math_data["base-clusters"]
    )

    max_group_count = 5
    init_centers = [group["center"] for group in math_data["group-clusters"]]

    loader = Loader(
        filepaths=[
            f"{fixture.data_dir}/votes.json",
            # Loading these helps generate mod_out_statement_ids
            f"{fixture.data_dir}/comments.json",
            f"{fixture.data_dir}/conversation.json",
        ]
    )

    _, _, mod_out_statement_ids, meta_statement_ids = process_statements(
        statement_data=loader.comments_data
    )

    result = run_clustering(
        votes=loader.votes_data,
        mod_out_statement_ids=mod_out_statement_ids,
        meta_statement_ids=meta_statement_ids,
        keep_participant_ids=fixture.keep_participant_ids,
        max_group_count=max_group_count,
        init_centers=init_centers,
        force_group_count=force_group_count,
    )
    assert result.outcome == AnalysisOutcome.SUCCESS
    result = result.result

    # Check group-aware-consensus calculations.
    calculated = helpers.simulate_api_response(
        result.statements_df["group-aware-consensus"].items()
    )
    expected = math_data["group-aware-consensus"]
    assert_dict_equal(calculated, expected)

    # Check PCA components and means
    assert isinstance(result.reducer, PCA)
    assert pytest.approx(result.reducer.components_[0]) == math_data["pca"]["comps"][0]
    assert pytest.approx(result.reducer.components_[1]) == math_data["pca"]["comps"][1]
    assert pytest.approx(result.reducer.mean_) == math_data["pca"]["center"]

    # Check projected statements
    # Convert [[x_1, y_1], [x_2, y_2], ...] into [[x_1, x_2, ...], list[y_1, y_2, ...]]
    actual = result.statements_df[["x", "y"]].values.transpose()
    expected = math_data["pca"]["comment-projection"]
    assert_array_almost_equal(actual, expected)

    # Check projected participants
    # Ensure we have as many expected coords as calculated coords.
    clustered_participants_df = result.participants_df.loc[
        result.participants_df["to_cluster"], :
    ]
    assert len(clustered_participants_df.index) == len(expected_projected_ptpts)

    for projection in expected_projected_ptpts:
        expected_xy = projection["xy"]
        calculated_xy = result.participants_df.loc[
            projection["participant_id"], ["x", "y"]
        ].values

        assert calculated_xy == pytest.approx(expected_xy)

    # Check that the cluster labels all match when K is forced to match.
    _, expected_cluster_labels = extract_data_from_polismath(math_data)
    clustered_participants_df = result.participants_df.loc[
        result.participants_df["to_cluster"], :
    ]
    calculated_cluster_labels = clustered_participants_df["cluster_id"].values
    assert_array_equal(calculated_cluster_labels, expected_cluster_labels)

    # Check extremity calculation
    expected = math_data["pca"]["comment-extremity"]
    calculated = result.statements_df["extremity"].tolist()
    assert_array_almost_equal(expected, calculated)

    # Check comment-priority calculcation
    expected = math_data["comment-priorities"]

    calculated = helpers.simulate_api_response(result.statements_df["priority"].items())
    assert_dict_equal(expected, calculated)

    # Check representative statements
    expected = math_data["repness"]
    calculated = helpers.simulate_api_response(result.repness)
    assert_dict_equal(expected, calculated)

    # Check consensus statements
    expected = math_data["consensus"]
    calculated = result.consensus
    assert_dict_equal(expected, calculated)


# For testing our code agaisnt real data with against larger conversations,
# we'll need to implement base clustering.
@pytest.mark.skip(
    reason="Polis warm-starts clustering from previous runs, which a single snapshot can't reproduce."
)
@pytest.mark.parametrize(
    "polis_convo_data", ["medium-no-meta", "medium-with-meta"], indirect=True
)
def test_run_clustering_real_data_medium(polis_convo_data):
    raise NotImplementedError


@pytest.mark.parametrize("polis_convo_data", ["small-no-meta"], indirect=True)
def test_run_clustering_is_reproducible(polis_convo_data):
    fixture = polis_convo_data

    loader = Loader(
        filepaths=[
            f"{fixture.data_dir}/votes.json",
            # Loading these helps generate mod_out_statement_ids
            f"{fixture.data_dir}/comments.json",
            f"{fixture.data_dir}/conversation.json",
        ]
    )

    _, _, mod_out_statement_ids, _ = process_statements(
        statement_data=loader.comments_data
    )

    cluster_run_1 = run_clustering(
        votes=loader.votes_data,
        mod_out_statement_ids=mod_out_statement_ids,
    )
    assert cluster_run_1.outcome == AnalysisOutcome.SUCCESS
    cluster_run_1 = cluster_run_1.result

    assert isinstance(cluster_run_1.clusterer, PolisKMeans)
    centers_1 = cluster_run_1.clusterer.cluster_centers_

    cluster_run_2 = run_clustering(
        votes=loader.votes_data,
        mod_out_statement_ids=mod_out_statement_ids,
        init_centers=centers_1,
    )
    assert cluster_run_2.outcome == AnalysisOutcome.SUCCESS
    cluster_run_2 = cluster_run_2.result

    # same number of clusters
    assert isinstance(cluster_run_2.clusterer, PolisKMeans)
    centers_2 = cluster_run_2.clusterer.cluster_centers_
    assert len(centers_1) == len(centers_2)
    assert_array_equal(centers_1, centers_2)

    # projected statements and cluster IDs
    assert_frame_equal(
        cluster_run_1.participants_df.loc[
            cluster_run_1.participants_df["to_cluster"],
            ["x", "y", "cluster_id"],
        ],
        cluster_run_2.participants_df.loc[
            cluster_run_2.participants_df["to_cluster"],
            ["x", "y", "cluster_id"],
        ],
    )
    # components/eigenvectors
    assert isinstance(cluster_run_1.reducer, PCA)
    assert isinstance(cluster_run_2.reducer, PCA)
    assert (
        cluster_run_1.reducer.components_.tolist()
        == cluster_run_2.reducer.components_.tolist()
    )
    # statement means
    assert cluster_run_1.reducer.mean_.tolist() == cluster_run_2.reducer.mean_.tolist()


def _load_polis_fixture_inputs(fixture):
    loader = Loader(
        filepaths=[
            f"{fixture.data_dir}/votes.json",
            f"{fixture.data_dir}/comments.json",
            f"{fixture.data_dir}/conversation.json",
        ]
    )
    _, _, mod_out_statement_ids, meta_statement_ids = process_statements(
        statement_data=loader.comments_data
    )
    return dict(
        votes=loader.votes_data,
        mod_out_statement_ids=mod_out_statement_ids,
        meta_statement_ids=meta_statement_ids,
        keep_participant_ids=fixture.math_data["in-conv"],
    )


@pytest.mark.parametrize(
    "polis_convo_data", ["medium-no-meta", "medium-with-meta"], indirect=True
)
def test_base_clusters_opt_in(polis_convo_data):
    inputs = _load_polis_fixture_inputs(polis_convo_data)

    default = run_clustering(**inputs, random_state=0)
    assert default.outcome == AnalysisOutcome.SUCCESS
    assert isinstance(default.result.clusterer, PolisKMeans)

    result = run_clustering(**inputs, random_state=0, base_clusters=True)
    assert result.outcome == AnalysisOutcome.SUCCESS
    result = result.result
    clusterer = result.clusterer
    assert isinstance(clusterer, PolisBaseClusteredKMeans)

    clustered = result.participants_df.loc[result.participants_df["to_cluster"], :]
    assert len(clusterer.base_cluster_centers_) == 100
    assert clusterer.base_counts_.sum() == len(clustered)
    assert_array_equal(clustered["cluster_id"].to_numpy(), clusterer.labels_)


@pytest.mark.parametrize(
    "polis_convo_data", ["medium-no-meta", "medium-with-meta"], indirect=True
)
def test_base_clusters_consistent_with_polis_when_seeded(polis_convo_data):
    """
    Seeded with Polis' final base and group centers, k-means should stay at
    Polis' result. That's close to circular: it doesn't test either stage's
    cold start or the choice of k. What it does check:

    - our projections and base-cluster means line up with Polis';
    - group centers are member-count-weighted means of base centers, as in
      Polis (dropping the weights changes the groups on medium-with-meta);
    - participants map through base clusters to groups correctly.

    Every center is seeded, so `init` only picks the k-means engine. It uses
    scikit-learn's (`init="k-means++"`): the Clojure-exact engine (`"polis"`)
    reproduces vectorz's distance rounding, which can't tell apart points that
    our projections place within ~1e-8 of Polis' rather than bit-for-bit.
    """
    math_data = polis_convo_data.math_data
    inputs = _load_polis_fixture_inputs(polis_convo_data)
    result = run_clustering(**inputs).result
    xy = result.participants_df.loc[result.participants_df["to_cluster"], ["x", "y"]]

    base_clusters = math_data["base-clusters"]
    polis_base_centers = np.column_stack([base_clusters["x"], base_clusters["y"]])
    polis_base_by_pid = {
        pid: bid
        for bid, members in zip(base_clusters["id"], base_clusters["members"])
        for pid in members
    }
    polis_group_by_pid = {
        pid: group["id"]
        for group in math_data["group-clusters"]
        for bid in group["members"]
        for pid in base_clusters["members"][base_clusters["id"].index(bid)]
    }

    # Polis' axis signs are arbitrary, so align ours to its base-cluster centers.
    our_base_means = np.array(
        [xy.loc[members].mean().to_numpy() for members in base_clusters["members"]]
    )
    signs = np.where(
        np.abs(our_base_means - polis_base_centers).sum(axis=0)
        <= np.abs(our_base_means + polis_base_centers).sum(axis=0),
        1,
        -1,
    )
    assert_array_almost_equal(our_base_means * signs, polis_base_centers)

    group_count = len(math_data["group-clusters"])
    estimator = PolisBaseClusteredKMeans(
        k_bounds=[group_count, group_count],
        init_centers=[group["center"] for group in math_data["group-clusters"]],
        base_init_centers=polis_base_centers,
        init="k-means++",
        random_state=0,
    ).fit(xy.to_numpy() * signs)

    # Polis' group centers are the count-weighted means of its base centers.
    for group in math_data["group-clusters"]:
        indexes = [base_clusters["id"].index(bid) for bid in group["members"]]
        assert np.average(
            polis_base_centers[indexes],
            axis=0,
            weights=np.array(base_clusters["count"])[indexes],
        ) == pytest.approx(group["center"])

    pids = xy.index
    assert helpers.as_partition(
        [polis_base_by_pid[pid] for pid in pids]
    ) == helpers.as_partition(estimator.base_labels_)
    assert helpers.as_partition(
        [polis_group_by_pid[pid] for pid in pids]
    ) == helpers.as_partition(estimator.labels_)


@pytest.mark.parametrize("polis_convo_data", ["small-no-meta"], indirect=True)
def test_base_clusters_rejects_unsupported_options(polis_convo_data):
    inputs = _load_polis_fixture_inputs(polis_convo_data)
    with pytest.raises(ValueError, match="candidate_group_counts"):
        run_clustering(**inputs, base_clusters=True, candidate_group_counts="all")
    with pytest.raises(ValueError, match="kmeans clusterer"):
        run_clustering(**inputs, base_clusters=True, clusterer="hdbscan")
    with pytest.raises(ValueError, match="Polis-compatible pipeline"):
        agora.run_pipeline(**inputs, base_clusters=True)
