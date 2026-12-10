# Real-data tests

These tests compare Red-Dwarf with real Polis conversations. They also compare
Red-Dwarf clustering with Polis' Clojure clustering of the same projections.

The data is not in the repo. It is in the **snapshot**: the
[`real-data-snapshot`](https://github.com/polis-community/red-dwarf/releases/tag/real-data-snapshot)
release. To make the snapshot, we:

1. Download the conversations in `conversations.toml`.
2. Project them with Red-Dwarf.
3. Cluster the projections with Polis' Clojure, at the commit in `clojure/deps.edn`.

## Run

```sh
make test-real-data          # Run the tests. Downloads the snapshot if necessary.
make test-real-data-report   # Compare our groups with Polis' saved groups. Information only.
make test-real-data-fetch    # Download the latest snapshot again.
```

## Update

| Condition | Action |
|---|---|
| You changed the PCA, and `test_projections_match_snapshot` fails | Save a new snapshot. Then refresh the fixture. |
| You add a conversation to `conversations.toml` | Save a new snapshot. |
| You change `:git/sha` in `clojure/deps.edn` | Save a new snapshot. Then refresh the fixture. |
| A test that compares with Clojure fails | Do not refresh. Find the Red-Dwarf bug. |

**Save a new snapshot.** In GitHub Actions, run the "Save Real-Data Snapshot"
workflow. This workflow also runs each month. To make a local snapshot, run
`make test-real-data-save`. This needs Java and the Clojure CLI. It does not
publish the snapshot.

**Refresh the fixture.** Run `make test-real-data-fixture`. Then commit the
changes. This command copies one conversation from the snapshot into
`tests/fixtures/polis-clojure-cold-clustering/`. `make check` uses this fixture
to compare with Clojure without the snapshot.
