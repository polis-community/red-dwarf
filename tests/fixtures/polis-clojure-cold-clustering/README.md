# Polis Clojure clustering, cold start

Output of Polis' own Clojure clustering (`polismath.math.clusters`), run from
scratch (no `last-clusters`) on fixed participant projections. It's used to check
that `PolisBaseClusteredKMeans` reproduces the Clojure's base clusters, group
clusterings for each k, silhouettes and chosen k.

- `input.json`: for each fixture, the clustered participant ids and their PCA
  projections from Red-Dwarf, with axis signs matched to Polis.
- `clojure-output.json`: base clusters, group clusterings for each k (2 to
  `max-k-fn`), silhouettes and best k. It follows `conversation.clj` from
  `:base-clusters` to `:group-clusterings-silhouettes`, without the k-smoother.

Generated with compdemocracy/polis at `ae153701f`:

```sh
# from the red-dwarf repo root
uv run python tests/fixtures/polis-clojure-cold-clustering/export_input.py \
  tests/fixtures/polis-clojure-cold-clustering/input.json
# from polis/math
clojure -M /path/to/red-dwarf/tests/fixtures/polis-clojure-cold-clustering/run_polis_clusters.clj \
  /path/to/input.json /path/to/clojure-output.json
```
