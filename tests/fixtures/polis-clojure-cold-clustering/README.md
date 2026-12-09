# Polis Clojure clustering, cold start

One conversation cut from the real-data snapshot (see `tests/real_data/`), so the
default test run checks `PolisClojureKMeans` and `PolisBaseClusteredKMeans`
against Polis' own Clojure clustering without downloading the snapshot.

- `projections.json`: Red-Dwarf's projections of the clustered participants, in
  Polis' axis signs.
- `clojure-output.json`: Polis' clustering of them from a cold start, by
  `tests/real_data/run_polis_clusters.clj` at compdemocracy/polis `ae153701f`.

4kaf74ejdk (https://pol.is/4kaf74ejdk, report r4dhywtph4mwxmptbnspp; 408
clustered participants) is here because it exercises the cases that need exact
Clojure behavior: a base cluster that empties and is dropped, and two
participants 1e-16 apart that Polis' distance formula ties.

To refresh, copy this conversation's entries from a snapshot's
`projections.json` and `clojure-output.json`.
