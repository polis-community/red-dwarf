import numpy as np
import pytest

from reddwarf.implementations.base import run_pipeline
from reddwarf.utils.reducer.base import get_reducer, run_reducer

UNKNOWN_REDUCER_MESSAGE = (
    r"Unknown reducer 'umap'; expected one of 'pca', 'pacmap', 'localmap'\."
)


def test_get_reducer_rejects_unknown_reducer():
    with pytest.raises(ValueError, match=UNKNOWN_REDUCER_MESSAGE):
        get_reducer(reducer="umap")  # ty: ignore[invalid-argument-type]


def test_run_reducer_rejects_unknown_reducer():
    with pytest.raises(ValueError, match=UNKNOWN_REDUCER_MESSAGE):
        run_reducer(vote_matrix=np.zeros((4, 3)), reducer="umap")  # ty: ignore[invalid-argument-type]


def test_run_pipeline_rejects_unknown_reducer():
    votes = [
        {
            "participant_id": participant,
            "statement_id": statement,
            "vote": 1 if (participant + statement) % 3 else -1,
        }
        for participant in range(10)
        for statement in range(8)
    ]

    with pytest.raises(ValueError, match=UNKNOWN_REDUCER_MESSAGE):
        run_pipeline(votes=votes, reducer="umap")  # ty: ignore[no-matching-overload]
