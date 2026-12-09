"""Write clustered participant projections, in Polis' axis signs, for run_polis_clusters.clj."""

import json
import sys
import warnings

import numpy as np

from reddwarf.data_loader import Loader
from reddwarf.implementations.base import AnalysisOutcome
from reddwarf.implementations.polis import run_clustering
from reddwarf.utils.statements import process_statements

FIXTURES = ["above-100-ptpts", "150ptpt-3gp-no-strict-no-meta"]


def export(name: str) -> dict:
    path = f"tests/fixtures/{name}"
    with open(f"{path}/math-pca2.json") as f:
        math = json.load(f)
    base_clusters = math["base-clusters"]

    loader = Loader(
        filepaths=[
            f"{path}/votes.json",
            f"{path}/comments.json",
            f"{path}/conversation.json",
        ]
    )
    _, _, mod_out, meta = process_statements(statement_data=loader.comments_data)
    pipeline_result = run_clustering(
        votes=loader.votes_data,
        mod_out_statement_ids=mod_out,
        meta_statement_ids=meta,
        keep_participant_ids=math["in-conv"],
    )
    assert pipeline_result.outcome == AnalysisOutcome.SUCCESS
    result = pipeline_result.result
    participants = result.participants_df
    xy = participants.loc[participants["to_cluster"], ["x", "y"]]

    # Polis' axis signs are arbitrary, so align ours to its base-cluster centers.
    polis_centers = np.column_stack([base_clusters["x"], base_clusters["y"]])
    our_means = np.array(
        [xy.loc[members].mean().to_numpy() for members in base_clusters["members"]]
    )
    signs = np.where(
        np.abs(our_means - polis_centers).sum(axis=0)
        <= np.abs(our_means + polis_centers).sum(axis=0),
        1,
        -1,
    )
    return {
        "pids": [int(pid) for pid in xy.index],
        "xy": (xy.to_numpy() * signs).tolist(),
    }


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    with open(sys.argv[1], "w") as f:
        json.dump({name: export(name) for name in FIXTURES}, f)
