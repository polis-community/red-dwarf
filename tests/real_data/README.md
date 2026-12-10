# Real-data tests

Check Red-Dwarf against real Polis conversations and against Polis' own Clojure
clustering, run on the same projections.

The data isn't in the repo. It's in the **snapshot**, a tarball published as the
[`real-data-snapshot`](https://github.com/polis-community/red-dwarf/releases/tag/real-data-snapshot)
release. Building it downloads the conversations in `conversations.toml`, projects
them with Red-Dwarf, and clusters those projections with Polis' Clojure at the
commit pinned in `clojure/deps.edn`.

## Run

```sh
make test-real-data     # downloads the snapshot if missing, then runs the tests
make test-real-data-report   # how close our groups are to Polis' saved groups (informational)
make test-real-data-fetch    # re-download the latest snapshot
```

## Update

| When | Do |
|---|---|
| `test_projections_match_snapshot` fails (our PCA changed on purpose) | Rebuild the snapshot, then refresh the fixture |
| Adding a conversation | Add it to `conversations.toml`, then rebuild the snapshot |
| Moving to a newer Polis | Change `:git/sha` in `clojure/deps.edn`, then rebuild the snapshot and refresh the fixture |
| A Clojure-match test fails | That's a Red-Dwarf bug, not stale data. Don't refresh |

**Rebuild the snapshot.** Run the "Save Real-Data Snapshot" workflow from the Actions
tab. It also runs monthly. Locally, `make test-real-data-save` builds the same
tarball (needs Java and the Clojure CLI) but doesn't publish it.

**Refresh the fixture.** `make test-real-data-fixture` copies one conversation from the
snapshot into `tests/fixtures/polis-clojure-cold-clustering/`, so `make check`
can compare against Clojure without the snapshot. Commit the result.
