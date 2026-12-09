"""
Checks against real Polis conversations from the real-data snapshot (see
tests/real_data/snapshot.py). Deselected by default; run with `make test-real-data`.

Only checks that should hold exactly live here. How closely our groups match
Polis' saved groups depends on Polis' warm starts, so that's reported by
`python -m tests.real_data.snapshot report` rather than asserted.
"""

import hashlib
import json
from functools import cache
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose

from tests.helpers import assert_matches_polis_clojure
from tests.real_data.snapshot import (
    base_center_means,
    clustered_projections,
    load_conversation,
    polis_axis_signs,
    project_conversation,
    run_polis_pipeline,
)

pytestmark = pytest.mark.real_data


@cache
def _read_json(path: Path):
    with open(path) as f:
        return json.load(f)


def test_snapshot_files_match_manifest(snapshot_dir: Path):
    manifest = _read_json(snapshot_dir / "manifest.json")
    for name, digest in manifest["files"].items():
        actual = hashlib.sha256((snapshot_dir / name).read_bytes()).hexdigest()
        assert actual == digest, name


def test_pca_matches_polis(snapshot_dir: Path, convo_id: str):
    """
    Our PCA puts each Polis base cluster's members where Polis put that base
    cluster's center. Base-cluster centers are member means, so this checks
    participant projections without needing Polis' own (unpublished) per-participant
    coordinates.
    """
    data = load_conversation(snapshot_dir / convo_id)
    xy = clustered_projections(run_polis_pipeline(data))
    base = data["math"]["base-clusters"]
    assert_allclose(
        base_center_means(xy, data["math"]) * polis_axis_signs(xy, data["math"]),
        np.column_stack([base["x"], base["y"]]),
        atol=1e-4,
    )


def test_projections_match_snapshot(snapshot_dir: Path, convo_id: str):
    """
    The Clojure output in the snapshot was computed from these projections. If
    this fails, Red-Dwarf's projections changed: regenerate the snapshot.
    """
    expected = _read_json(snapshot_dir / "projections.json")[convo_id]
    actual = project_conversation(snapshot_dir / convo_id)
    assert actual["pids"] == expected["pids"]
    assert_allclose(actual["xy"], expected["xy"], atol=1e-9)


def test_base_clusters_match_polis_clojure(snapshot_dir: Path, convo_id: str):
    projections = _read_json(snapshot_dir / "projections.json")[convo_id]
    expected = _read_json(snapshot_dir / "clojure-output.json")[convo_id]
    assert_matches_polis_clojure(projections["pids"], projections["xy"], expected)
