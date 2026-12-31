import csv

import pytest

from reddwarf.data_exporter import Exporter


@pytest.mark.parametrize(
    ("math_data", "expected"),
    [
        ({"in-conv": [9, 2]}, "2"),
        ({"in-conv": []}, "0"),
        ({"in-conv": [2, 5, 9]}, "3"),
        ({"n": 3}, "3"),
        ({}, "3"),
    ],
)
def test_summary_voters_in_conv(tmp_path, math_data, expected):
    votes = [
        {"participant_id": pid, "statement_id": sid, "vote": 1, "modified": 1700000000}
        for pid, sid in [(9, 2), (5, 1), (2, 1), (9, 1)]
    ]
    exporter = Exporter(votes, [], math_data, {"conversation_id": 1}, "")
    exporter.export(str(tmp_path))

    with (tmp_path / "summary.csv").open(newline="") as f:
        summary = dict(csv.reader(f))
    assert summary["voters"] == "3"
    assert summary["voters-in-conv"] == expected
