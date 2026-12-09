import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.patches import Polygon

from reddwarf import data_presenter
from reddwarf.data_loader import Loader
from reddwarf.data_presenter import (
    generate_figure,
    generate_figure_polis,
    generate_vote_heatmap,
    print_consensus,
    print_repness,
    print_selected_statements,
)
from reddwarf.implementations.base import AnalysisOutcome
from reddwarf.implementations.polis import run_clustering
from reddwarf.types.polis import PolisRepness
from reddwarf.utils.statements import process_statements


@pytest.fixture
def shown_figures(monkeypatch):
    """Capture figures passed to plt.show() instead of displaying them."""
    figures = []
    monkeypatch.setattr(data_presenter.plt, "show", lambda: figures.append(plt.gcf()))
    yield figures
    plt.close("all")


@pytest.fixture
def small_convo_result(polis_convo_data):
    loader = Loader(
        filepaths=[
            f"{polis_convo_data.data_dir}/votes.json",
            f"{polis_convo_data.data_dir}/comments.json",
            f"{polis_convo_data.data_dir}/conversation.json",
        ]
    )
    _, _, mod_out_statement_ids, _ = process_statements(
        statement_data=loader.comments_data
    )
    outcome = run_clustering(
        votes=loader.votes_data, mod_out_statement_ids=mod_out_statement_ids
    )
    assert outcome.outcome == AnalysisOutcome.SUCCESS
    return outcome.result, loader.comments_data


def test_print_repness_minimal():
    mock_repness: PolisRepness = {
        "0": [
            {
                "tid": 0,
                "n-success": 9,
                "n-trials": 10,
                "p-success": 0.83,
                "p-test": 2.89,
                "repness": 1.7,
                "repness-test": 2.1,
                "repful-for": "agree",
            },
        ],
        "1": [
            {
                "tid": 1,
                "n-success": 9,
                "n-trials": 10,
                "p-success": 0.83,
                "p-test": 2.89,
                "repness": 1.7,
                "repness-test": 2.1,
                "repful-for": "disagree",
            },
        ],
    }

    mock_statements = [
        {"statement_id": 0, "txt": "This is the first statement"},
        {"statement_id": 1, "txt": "This is the second statement."},
    ]

    print_repness(repness=mock_repness, statements_data=mock_statements)


@pytest.mark.skip(reason="Not yet implemented.")
def test_print_repness_real_data():
    raise NotImplementedError


def three_clusters():
    rng = np.random.default_rng(0)
    coords = np.vstack(
        [
            rng.normal(loc, 0.3, size=(n, 2))
            for loc, n in [((-3, 0), 10), ((3, 0), 10), ((0, 3), 2)]
        ]
    )
    labels = np.array([0] * 10 + [1] * 10 + [2] * 2)
    return coords, labels


def test_generate_figure_scatter_only(shown_figures):
    coords, _ = three_clusters()
    generate_figure(coord_data=coords)

    assert len(shown_figures) == 1
    ax = shown_figures[0].axes[0]
    assert len(ax.collections[0].get_offsets()) == len(coords)
    assert not [p for p in ax.patches if isinstance(p, Polygon)]
    assert not ax.xaxis_inverted()


def test_generate_figure_with_clusters_and_labels(shown_figures):
    coords, labels = three_clusters()
    generate_figure(
        coord_data=coords,
        coord_labels=[f"p{i}" for i in range(len(coords))],
        cluster_labels=labels,
        flip_x=True,
        flip_y=True,
    )

    fig = shown_figures[0]
    ax = fig.axes[0]
    # Hulls for the two clusters with 3+ points; the 2-point cluster is skipped.
    assert len([p for p in ax.patches if isinstance(p, Polygon)]) == 2
    assert len(ax.texts) == len(coords)
    assert ax.xaxis_inverted() and ax.yaxis_inverted()
    # Colorbar ticks use group letters.
    colorbar_ax = fig.axes[1]
    assert [t.get_text() for t in colorbar_ax.get_yticklabels()] == ["A", "B", "C"]


@pytest.mark.parametrize("polis_convo_data", ["small-no-meta"], indirect=True)
def test_generate_figure_polis(shown_figures, small_convo_result):
    result, _ = small_convo_result
    n_clustered = result.participants_df["cluster_id"].notnull().sum()
    n_groups = len(result.clusterer.cluster_centers_)

    generate_figure_polis(result, show_guesses=True)

    ax = shown_figures[0].axes[0]
    # Each clustered participant, plus one point per initial center guess.
    assert len(ax.collections[-1].get_offsets()) == n_clustered + n_groups
    assert len(ax.texts) == n_clustered
    assert ax.xaxis_inverted()


# seaborn 0.13.2's heatmap calls Colormap.set_bad, which matplotlib 3.11 plans to
# deprecate. Not ours to fix; drop this once seaborn stops calling it.
@pytest.mark.filterwarnings(
    "ignore:The set_bad function will be deprecated:PendingDeprecationWarning"
)
def test_generate_vote_heatmap(shown_figures):
    votes = pd.DataFrame([[1, -1, None], [0, 1, 1]], dtype=float)
    generate_vote_heatmap(votes)
    assert len(shown_figures) == 1


def test_print_consensus(capsys):
    consensus = {
        "agree": [{"tid": 0, "n-success": 3, "n-trials": 4}],
        "disagree": [],
    }
    statements = [{"statement_id": 0, "txt": "Bikes are great"}]

    print_consensus(consensus=consensus, statements_data=statements)  # ty: ignore[invalid-argument-type]

    out = capsys.readouterr().out
    assert "* Bikes are great" in out
    assert "75% of everyone who voted on statement 0 agreed." in out
    assert "## FOR DISAGREEMENT\n\nNone." in out


@pytest.mark.parametrize("polis_convo_data", ["small-no-meta"], indirect=True)
def test_print_selected_statements(capsys, small_convo_result):
    result, statements = small_convo_result
    print_selected_statements(result, statements_data=statements)

    out = capsys.readouterr().out
    assert "# CONSENSUS STATEMENTS" in out
    assert "# GROUP-REPRESENTATIVE STATEMENTS" in out
    assert "## GROUP A" in out
