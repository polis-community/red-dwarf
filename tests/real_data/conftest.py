import os
from pathlib import Path

import pytest

from tests.real_data.snapshot import conversation_ids

# `make test-real-data-fetch` downloads the latest snapshot here.
SNAPSHOT_DIR = Path(
    os.environ.get("REDDWARF_REAL_DATA_DIR", ".cache/real-data/real-data-snapshot")
)
NO_SNAPSHOT = (
    f"No real-data snapshot at {SNAPSHOT_DIR}. Run `make test-real-data-fetch`."
)


@pytest.fixture(scope="session")
def snapshot_dir() -> Path:
    if not SNAPSHOT_DIR.is_dir():
        pytest.skip(NO_SNAPSHOT)
    return SNAPSHOT_DIR


def pytest_generate_tests(metafunc):
    """Run each test that takes `convo_id` once per conversation in the snapshot."""
    if "convo_id" not in metafunc.fixturenames:
        return
    if SNAPSHOT_DIR.is_dir():
        metafunc.parametrize("convo_id", conversation_ids(SNAPSHOT_DIR))
    else:
        metafunc.parametrize(
            "convo_id", [pytest.param(None, marks=pytest.mark.skip(reason=NO_SNAPSHOT))]
        )
