"""
Build and read the real-data snapshot. See tests/real_data/README.md.

Layout:

    real-data-snapshot/
        manifest.json            # sources, commits, counts, checksums
        projections.json         # {conversation_id: {pids, xy}}, in Polis' axis signs
        clojure-output.json      # Polis' clustering of projections.json, cold start
        <conversation_id>/
            csv/*.csv            # Polis CSV export, verbatim
            json/conversation.json, math-pca2.json, votes.json   # Polis JSON API
            json/comments.json   # all statements, incl. moderated out (from the CSV export)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

CONVERSATIONS_TOML = Path(__file__).with_name("conversations.toml")
POLIS_DEPS_EDN = Path(__file__).parent / "clojure/deps.edn"
CSV_EXPORT_FILES = [
    "comments.csv",
    "votes.csv",
    "summary.csv",
    "participant-votes.csv",
    "comment-groups.csv",
]

# The conversation cut into the offline fixture: a base cluster empties and is
# dropped, and two participants 1e-16 apart tie under Polis' distance formula.
FIXTURE_CONVERSATION_ID = "4kaf74ejdk"
FIXTURE_DIR = Path(__file__).parents[1] / "fixtures/polis-clojure-cold-clustering"


def read_conversation_list() -> list[dict]:
    if sys.version_info < (3, 11):
        raise RuntimeError(
            "Building a real-data snapshot needs Python 3.11+ (tomllib)."
        )
    import tomllib

    with open(CONVERSATIONS_TOML, "rb") as f:
        return tomllib.load(f)["conversations"]


def _read_json(path: Path):
    with open(path) as f:
        return json.load(f)


def _write_json(path: Path, data, indent: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=indent)


# ---------------------------------------------------------------------------
# download
# ---------------------------------------------------------------------------


def fetch_missing_participant_votes(api, api_votes: list, csv_votes: list) -> list:
    """
    Fetch API votes for participants in the CSV export but not the API download.

    Loader fetches participant ids up to the math's participant count `n`, so it
    misses the highest ids when Polis skipped one. We keep API votes (millisecond
    timestamps) rather than the CSV's (second timestamps, so some re-votes tie).
    """
    from reddwarf.models import Vote

    have = {vote["participant_id"] for vote in api_votes}
    missing = sorted({vote["participant_id"] for vote in csv_votes} - have)
    votes = []
    for pid in missing:
        r = api.session.get(
            api.polis_instance_url + "/api/v3/votes",
            params={"pid": pid, "conversation_id": api.conversation_id},
        )
        r.raise_for_status()
        for vote in r.json():
            vote = Vote(**vote).model_dump(mode="json")
            vote["vote"] = -vote["vote"]  # The API inverts vote signs; see Loader.
            votes.append(vote)
    if missing:
        print(f"  fetched {len(votes)} votes for missed participants {missing}")
    return votes


def download(out_dir: Path) -> None:
    from reddwarf.data_loader import Loader

    for convo in read_conversation_list():
        convo_id, report_id = convo["conversation_id"], convo["report_id"]
        convo_dir = out_dir / convo_id
        print(f"[{convo_id}] JSON API (math, conversation, votes)...", flush=True)
        api = Loader(
            conversation_id=convo_id, report_id=report_id, is_cache_enabled=False
        )
        _write_json(convo_dir / "json/conversation.json", api.conversation_data)
        _write_json(convo_dir / "json/math-pca2.json", api.math_data)

        # The JSON API only lists moderated-in statements to non-owners, so take
        # statements from the CSV export, with is_meta patched in from the API.
        print(f"[{convo_id}] CSV export (all statements)...", flush=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # "CSV import is missing is_meta field..."
            export = Loader(
                conversation_id=convo_id,
                report_id=report_id,
                data_source="csv_export",
                is_cache_enabled=False,
            )
        _write_json(convo_dir / "json/comments.json", export.comments_data)

        votes = api.votes_data + fetch_missing_participant_votes(
            api, api.votes_data, export.votes_data
        )
        _write_json(convo_dir / "json/votes.json", votes)

        directory_url = export.get_polis_export_directory_url(report_id)
        for name in CSV_EXPORT_FILES:
            r = export.session.get(directory_url + name)
            r.raise_for_status()
            (convo_dir / "csv").mkdir(parents=True, exist_ok=True)
            (convo_dir / "csv" / name).write_bytes(r.content)

        print(
            f"[{convo_id}] {len(export.comments_data)} statements "
            f"({len(api.comments_data)} via API), {len(votes)} votes",
            flush=True,
        )


# ---------------------------------------------------------------------------
# project
# ---------------------------------------------------------------------------


def load_conversation(convo_dir: Path) -> dict:
    return {
        "votes": _read_json(convo_dir / "json/votes.json"),
        "statements": _read_json(convo_dir / "json/comments.json"),
        "math": _read_json(convo_dir / "json/math-pca2.json"),
    }


def run_polis_pipeline(data: dict, **kwargs):
    """
    Run Red-Dwarf's Polis pipeline on the inputs Polis clustered: its saved
    moderation (`mod-out`, `meta-tids`) and in-conversation participants.

    Uses an exact PCA solver. Polis' saved moderation can lag its current rules (e.g. older conversations
    don't count meta statements as moderated out), so we use it rather than
    deriving moderation from the statements. `moderation_differences` reports
    where the two disagree.
    """
    from reddwarf.implementations.base import AnalysisOutcome
    from reddwarf.implementations.polis import run_clustering

    math = data["math"]
    outcome = run_clustering(
        votes=data["votes"],
        mod_out_statement_ids=math["mod-out"],
        meta_statement_ids=math.get("meta-tids") or [],
        keep_participant_ids=math["in-conv"],
        # sklearn's default picks a randomized, approximate solver for larger
        # matrices, which is off from Polis by up to ~2e-3 and varies run to run.
        reducer_kwargs={"svd_solver": "full"},
        **kwargs,
    )
    assert outcome.outcome == AnalysisOutcome.SUCCESS, outcome.outcome
    return outcome.result


def moderation_differences(data: dict) -> str:
    """Where Red-Dwarf's moderation of all statements disagrees with Polis' saved math."""
    from reddwarf.utils.statements import process_statements

    _, _, mod_out, meta = process_statements(statement_data=data["statements"])
    math = data["math"]
    parts = []
    for name, ours, theirs in [
        ("mod-out", mod_out, math["mod-out"]),
        ("meta", meta, math.get("meta-tids") or []),
    ]:
        only_ours = sorted(set(ours) - set(theirs))
        only_polis = sorted(set(theirs) - set(ours))
        if only_ours:
            parts.append(f"{name} +{len(only_ours)} ours")
        if only_polis:
            parts.append(f"{name} +{len(only_polis)} Polis'")
    return ", ".join(parts) or "same"


def clustered_projections(result):
    participants = result.participants_df
    return participants.loc[participants["to_cluster"], ["x", "y"]]


def polis_axis_signs(xy, math: dict) -> np.ndarray:
    """
    Polis' axis signs are arbitrary, so pick ours to match its base-cluster
    centers, using the mean of each base cluster's members in our projection.
    """
    base = math["base-clusters"]
    polis_centers = np.column_stack([base["x"], base["y"]])
    our_means = base_center_means(xy, math)
    return np.where(
        np.abs(our_means - polis_centers).sum(axis=0)
        <= np.abs(our_means + polis_centers).sum(axis=0),
        1,
        -1,
    )


def base_center_means(xy, math: dict) -> np.ndarray:
    return np.array(
        [
            xy.loc[members].mean().to_numpy()
            for members in math["base-clusters"]["members"]
        ]
    )


def project_conversation(convo_dir: Path) -> dict:
    data = load_conversation(convo_dir)
    xy = clustered_projections(run_polis_pipeline(data))
    signs = polis_axis_signs(xy, data["math"])
    return {
        "pids": [int(pid) for pid in xy.index],
        "xy": (xy.to_numpy() * signs).tolist(),
    }


def conversation_ids(snapshot_dir: Path) -> list[str]:
    return sorted(p.name for p in snapshot_dir.iterdir() if (p / "json").is_dir())


def project(snapshot_dir: Path) -> None:
    projections = {}
    for convo_id in conversation_ids(snapshot_dir):
        print(f"[{convo_id}] projecting...", flush=True)
        projections[convo_id] = project_conversation(snapshot_dir / convo_id)
    _write_json(snapshot_dir / "projections.json", projections)


# ---------------------------------------------------------------------------
# manifest
# ---------------------------------------------------------------------------


def _git_commit() -> str:
    if os.environ.get("GITHUB_SHA"):
        return os.environ["GITHUB_SHA"]
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()


def polis_commit() -> str:
    """The compdemocracy/polis commit that run_polis_clusters.clj runs, from deps.edn."""
    match = re.search(r':git/sha\s+"([0-9a-f]{40})"', POLIS_DEPS_EDN.read_text())
    assert match, f"No :git/sha in {POLIS_DEPS_EDN}"
    return match.group(1)


def manifest(snapshot_dir: Path) -> None:
    notes = {c["conversation_id"]: c for c in read_conversation_list()}
    conversations = []
    for convo_id in conversation_ids(snapshot_dir):
        convo_dir = snapshot_dir / convo_id
        math = _read_json(convo_dir / "json/math-pca2.json")
        statements = _read_json(convo_dir / "json/comments.json")
        conversations.append(
            {
                "conversation_id": convo_id,
                "report_id": notes[convo_id]["report_id"],
                "note": notes[convo_id].get("note", ""),
                "participants_in_conv": len(math["in-conv"]),
                "groups": len(math["group-clusters"]),
                "statements": len(statements),
                "votes": len(_read_json(convo_dir / "json/votes.json")),
                "last_vote_timestamp": math.get("lastVoteTimestamp"),
            }
        )
    files = {
        str(path.relative_to(snapshot_dir)): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in sorted(snapshot_dir.rglob("*"))
        if path.is_file() and path.name != "manifest.json"
    }
    _write_json(
        snapshot_dir / "manifest.json",
        {
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "red_dwarf_commit": _git_commit(),
            "polis_commit": polis_commit(),
            "conversations": conversations,
            "files": files,
        },
        indent=2,
    )


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------


def matched_share(theirs: np.ndarray, ours: np.ndarray) -> float:
    """Share of participants in the same group, under the best group matching."""
    from scipy.optimize import linear_sum_assignment

    a, b = np.unique(theirs), np.unique(ours)
    overlap = np.array([[np.sum((theirs == x) & (ours == y)) for y in b] for x in a])
    rows, cols = linear_sum_assignment(-overlap)
    return overlap[rows, cols].sum() / len(theirs)


def polis_groups_by_participant(math: dict) -> dict[int, int]:
    base = math["base-clusters"]
    members = dict(zip(base["id"], base["members"]))
    return {
        pid: group["id"]
        for group in math["group-clusters"]
        for bid in group["members"]
        for pid in members[bid]
    }


def report(snapshot_dir: Path) -> str:
    """Markdown table: how close Red-Dwarf's groups come to Polis' saved groups."""
    lines = [
        "| conversation | participants | Polis groups | prior pipeline | `base_clusters=True` | moderation vs Polis |",
        "|---|---|---|---|---|---|",
    ]

    def describe(labels, theirs):
        sizes = "/".join(str(n) for n in sorted(np.bincount(labels), reverse=True))
        return (
            f"k={len(np.unique(labels))} ({sizes}), {matched_share(theirs, labels):.1%}"
        )

    for convo_id in conversation_ids(snapshot_dir):
        data = load_conversation(snapshot_dir / convo_id)
        polis = polis_groups_by_participant(data["math"])
        sizes = np.bincount(list(polis.values()))
        cells = []
        for kwargs in ({}, {"base_clusters": True}):
            result = run_polis_pipeline(data, random_state=0, **kwargs)
            df = result.participants_df
            df = df[df["to_cluster"] & df.index.isin(list(polis))]
            ours = df["cluster_id"].astype(int).to_numpy()
            theirs = np.array([polis[pid] for pid in df.index])
            cells.append(describe(ours, theirs))
        polis_sizes = "/".join(str(n) for n in sorted(sizes[sizes > 0], reverse=True))
        lines.append(
            f"| {convo_id} | {len(polis)} | k={len(data['math']['group-clusters'])} "
            f"({polis_sizes}) | {cells[0]} | {cells[1]} | {moderation_differences(data)} |"
        )
    lines += [
        "",
        "Percentages are the share of participants in the same group as Polis' saved "
        "output. Both pipelines start cold; Polis warm-starts from earlier runs, so "
        "this isn't expected to reach 100%. Both use Polis' saved moderation; the last "
        "column compares it with Red-Dwarf's `process_statements` on all statements.",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# fixture
# ---------------------------------------------------------------------------


def fixture(snapshot_dir: Path) -> None:
    """Copy one conversation's projections and Clojure output into the offline fixture."""
    for name in ("projections.json", "clojure-output.json"):
        entry = _read_json(snapshot_dir / name)[FIXTURE_CONVERSATION_ID]
        with open(FIXTURE_DIR / name, "w") as f:
            json.dump({FIXTURE_CONVERSATION_ID: entry}, f, separators=(",", ":"))
            f.write("\n")
        print(f"wrote {FIXTURE_DIR / name}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("download", "project", "manifest", "report", "fixture"):
        p = sub.add_parser(name)
        p.add_argument("snapshot_dir", type=Path)
    args = parser.parse_args(argv)

    warnings.simplefilter("ignore")
    if args.command == "download":
        download(args.snapshot_dir)
    elif args.command == "project":
        project(args.snapshot_dir)
    elif args.command == "manifest":
        manifest(args.snapshot_dir)
    elif args.command == "report":
        print(report(args.snapshot_dir))
    elif args.command == "fixture":
        fixture(args.snapshot_dir)


if __name__ == "__main__":
    sys.exit(main())
