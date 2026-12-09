import pytest

from reddwarf.data_loader import Loader
from reddwarf.utils import matrix as MatrixUtils
from reddwarf.utils import polismath
from reddwarf.utils.polismath import get_corrected_centroid_guesses


# TODO: Figure out if in-conv is always equivalent. If so, remove this test.
@pytest.mark.parametrize(
    "polis_convo_data",
    ["small-no-meta", "small-with-meta", "medium-with-meta", "medium-no-meta"],
    indirect=True,
)
def test_extract_data_from_polismath(polis_convo_data):
    fixture = polis_convo_data
    expected = fixture.math_data["in-conv"]

    actual_participant_ids, *_ = polismath.extract_data_from_polismath(
        fixture.math_data
    )

    assert sorted(expected) == actual_participant_ids


# This check is to ensure that the vote_data used to assemble the vote_matrix
# matches what polismath is calculating from. Sometimes votes from random
# participants just don't get returned via API.
#
# Any dataset used to testing should be parameterized here.
#
# Example: participant 50 has 4 votes in exports CSVs and polismath user-vote-count data:
#   https://pol.is/api/v3/math/pca2?conversation_id=6ukkcvfbre
# But no votes show up here:
#   https://pol.is/api/v3/votes?conversation_id=6ukkcvfbre&pid=50
#
# These conversations also have data integrity issues:
#   - https://pol.is/report/r64ajcsmp9butzxhzj44c ("small-no-meta-bad", see above)
#   - https://pol.is/report/r5ackfcj5dmawnt2de7x7
#   - https://pol.is/report/r45ru4zfmutun54ttskne
#
# TODO: Investigate what causes conversations to have missing votes.
#       For now, leaning on other conversations or CSV export mitigates the issue.
@pytest.mark.parametrize(
    "polis_convo_data",
    ["small-no-meta", "small-with-meta", "medium-with-meta", "medium-no-meta"],
    indirect=True,
)
def test_user_vote_count_sanity_check(polis_convo_data):
    fixture = polis_convo_data
    expected_user_vote_counts = fixture.math_data["user-vote-counts"]
    # Convert keys from string to int for later comparison.
    expected_user_vote_counts = {
        int(k): v for k, v in expected_user_vote_counts.items()
    }

    loader = Loader(filepaths=[f"{fixture.data_dir}/votes.json"])
    real_vote_matrix = MatrixUtils.generate_raw_matrix(votes=loader.votes_data)
    actual_user_vote_counts = real_vote_matrix.count(axis="columns")

    assert expected_user_vote_counts == actual_user_vote_counts.to_dict()


@pytest.fixture
def mock_math_data():
    return {
        "group-clusters": [{"center": [1.0, 2.0]}, {"center": [-3.0, 4.0]}],
        "base-clusters": {"x": [5.0, -6.0], "y": [7.0, -8.0]},
    }


def test_get_corrected_centroid_guesses_default_flip(mock_math_data):
    result = get_corrected_centroid_guesses(mock_math_data)
    assert result == [[-1.0, -2.0], [3.0, -4.0]]


def test_get_corrected_centroid_guesses_unflip_x(mock_math_data):
    result = get_corrected_centroid_guesses(mock_math_data, flip_x=False)
    assert result == [[1.0, -2.0], [-3.0, -4.0]]


def test_get_corrected_centroid_guesses_unflip_y(mock_math_data):
    result = get_corrected_centroid_guesses(mock_math_data, flip_y=False)
    assert result == [[-1.0, 2.0], [3.0, 4.0]]


def test_get_corrected_centroid_guesses_group_unflip_both(mock_math_data):
    result = get_corrected_centroid_guesses(
        mock_math_data, source="group-clusters", flip_x=False, flip_y=False
    )
    assert result == [[1.0, 2.0], [-3.0, 4.0]]


def test_get_corrected_centroid_guesses_base_clusters_unflip_x(mock_math_data):
    result = get_corrected_centroid_guesses(
        mock_math_data, source="base-clusters", flip_x=False
    )
    assert result == [[5.0, -7.0], [-6.0, 8.0]]


def test_get_corrected_centroid_guesses_base_clusters_unflip_y(mock_math_data):
    result = get_corrected_centroid_guesses(
        mock_math_data, source="base-clusters", flip_y=False
    )
    assert result == [[-5.0, 7.0], [6.0, -8.0]]


def test_get_corrected_centroid_guesses_unknown_source(mock_math_data):
    with pytest.raises(ValueError, match="Unknown source 'invalid-source'"):
        get_corrected_centroid_guesses(
            mock_math_data,
            source="invalid-source",  # ty: ignore[invalid-argument-type]
        )


def _run_fixture(fixture, **kwargs):
    from reddwarf.implementations.polis import run_clustering
    from reddwarf.utils.statements import process_statements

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
    result = run_clustering(
        votes=loader.votes_data,
        mod_out_statement_ids=mod_out_statement_ids,
        meta_statement_ids=meta_statement_ids,
        keep_participant_ids=fixture.math_data["in-conv"],
        **kwargs,
    )
    return result.result


@pytest.mark.parametrize("polis_convo_data", ["small-no-meta"], indirect=True)
def test_to_polis_base_cluster_keys_matches_polis_without_base_clusters(
    polis_convo_data,
):
    # Below 100 participants, Polis base clusters hold one participant each
    # (or several at an identical position). Compare per participant.
    math_data = polis_convo_data.math_data
    group_count = len(math_data["group-clusters"])
    result = _run_fixture(
        polis_convo_data,
        force_group_count=group_count,
        init_centers=[
            [-x, -y] for x, y in (g["center"] for g in math_data["group-clusters"])
        ],
    )

    keys = polismath.to_polis_base_cluster_keys(result, flip_x=True, flip_y=True)

    def by_pid(base_clusters, votes_base):
        out = {}
        for i, members in enumerate(base_clusters["members"]):
            for pid in members:
                out[pid] = {
                    "xy": (base_clusters["x"][i], base_clusters["y"][i]),
                    "votes": {
                        str(tid): tuple(v[k][i] for k in "ADS")
                        for tid, v in votes_base.items()
                    },
                }
        return out

    ours = by_pid(keys["base-clusters"], keys["votes-base"])
    theirs = by_pid(math_data["base-clusters"], math_data["votes-base"])
    assert ours.keys() == theirs.keys()
    for pid in theirs:
        assert ours[pid]["xy"] == pytest.approx(theirs[pid]["xy"])
        assert ours[pid]["votes"] == theirs[pid]["votes"]

    assert keys["bidToPid"] == keys["base-clusters"]["members"]
    assert sum(keys["base-clusters"]["count"]) == len(math_data["in-conv"])

    def groups_as_pid_sets(group_clusters, base_clusters):
        return sorted(
            sorted(
                pid
                for bid in g["members"]
                for pid in base_clusters["members"][base_clusters["id"].index(bid)]
            )
            for g in group_clusters
        )

    assert groups_as_pid_sets(
        keys["group-clusters"], keys["base-clusters"]
    ) == groups_as_pid_sets(math_data["group-clusters"], math_data["base-clusters"])


@pytest.mark.parametrize("polis_convo_data", ["medium-with-meta"], indirect=True)
def test_to_polis_base_cluster_keys_with_base_clusters(polis_convo_data):
    result = _run_fixture(polis_convo_data, random_state=0, base_clusters=True)
    keys = polismath.to_polis_base_cluster_keys(result)
    base_clusters = keys["base-clusters"]
    clustered = result.participants_df.loc[result.participants_df["to_cluster"], :]

    assert base_clusters["id"] == list(range(100))
    for field in ["members", "x", "y", "count"]:
        assert len(base_clusters[field]) == 100
    assert base_clusters["count"] == [len(m) for m in base_clusters["members"]]
    assert sorted(pid for m in base_clusters["members"] for pid in m) == sorted(
        clustered.index
    )

    # Every base cluster is in exactly one group, and its members share that group.
    bids_in_groups = sorted(bid for g in keys["group-clusters"] for bid in g["members"])
    assert bids_in_groups == list(range(100))
    for group in keys["group-clusters"]:
        for bid in group["members"]:
            assert set(clustered.loc[base_clusters["members"][bid], "cluster_id"]) == {
                group["id"]
            }

    # Vote tallies add up to the raw votes of clustered participants.
    votes = result.raw_vote_matrix.loc[clustered.index, :]
    for tid, tally in keys["votes-base"].items():
        assert sum(tally["A"]) == (votes[tid] == 1).sum()
        assert sum(tally["D"]) == (votes[tid] == -1).sum()
        assert sum(tally["S"]) == votes[tid].notna().sum()
