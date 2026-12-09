# Plan: opt-in Polis base clustering

## Status

Proposed (2026-12-08). Not implemented.

## Context

Red-Dwarf finds opinion groups straight from participant projections. The README's
"Base clusters and eventual display buckets" section records that as a deliberate
choice, and this plan keeps it as the default.

The cost of that choice is Polis parity on conversations with more than about 100
clustered participants. Polis first compresses participants into up to 100 base
clusters, then runs group k-means on those centers. Group membership therefore
depends on which base cluster each participant landed in. The parity test for medium
conversations is skipped because of this:
`tests/implementations/test_polis.py::test_run_clustering_real_data_medium`, with the
comment "we'll need to implement base clustering".

Polis base clustering is also **stateful**. Every update starts from the previous
update's base clusters, and Polis never rebuilds them from scratch. Both medium
fixtures show the history:

| Fixture | Base clusters | Highest base-cluster id | In-conv participants | Groups |
|---|---|---|---|---|
| `above-100-ptpts` | 100 | 140 | 208 | 4 |
| `150ptpt-3gp-no-strict-no-meta` | 100 | 110 | 121 | 3 |

Ids above 99 only come from the warm-start step that splits off outliers over many
updates. A cold run on the final snapshot can't reproduce that history. A **warm
start from the exported `base-clusters`** can, which is how the small parity test
already seeds groups from the exported `group-clusters` centers.

## Proposal

Add an opt-in `polis` mode that mirrors the Clojure math worker:
eligible participants → base k-means (k=100, warm-startable) → weighted group k-means
over base-cluster centers → expand back to participants.

The default pipeline keeps its current behavior. The planned display buckets in the
README stay a separate feature: they are drawn after groups are found and don't
change membership. Polis base clusters do change membership.

## Behavior to reproduce

Source: `compdemocracy/polis`, `math/src/polismath/math/clusters.clj` and
`math/src/polismath/math/conversation.clj`. The `:in-conv` node is at lines 240-266
and `:base-clusters` at 400-423.

### Eligibility (`in_conv`)

```
in_conv = prev_in_conv | {pid : vote_count[pid] >= min(7, n_cmts)}
if len(in_conv) < 15:
    add the top (15 - len) remaining pids by vote count, descending
```

- Vote counts come from the **raw** matrix, so votes on moderated-out comments count.
- Once a participant is in, they stay in.
- Projections are still computed for participants outside `in_conv`, but those
  participants get no cluster.

Red-Dwarf's `get_clusterable_participant_ids` already applies the `>=` threshold. What it
lacks is the top-15 fill and the stickiness. Stickiness can come from
`keep_participant_ids` seeded from the exported `in-conv`.

### Base k-means: `kmeans(X, k=100, last_clusters=None, max_iters=100)`

Clusters are `{id, members: [pid], center: [x, y]}`. Distances are Euclidean, and
none of the base-level steps are weighted.

**Cold start** (no `last_clusters`): take distinct rows in data order and use the
first k as centers, with ids 0..k-1. Clojure's data order is the iteration order of
a hash set, so it can't be matched exactly. Use sorted pid order and treat
cold-start parity as out of scope.

**Warm start** (`clean-start-clusters`):

1. **Safe recenter.** For each old cluster, keep only members that are still in `X`.
   Drop clusters left empty, and move each remaining center to the mean of its
   members. If nothing survives, make one cluster holding all of `X`, with id
   `max(old ids) + 1`.
2. **Merge identical centers.** When two centers are exactly equal, merge them. The
   merged cluster keeps the id of the larger one, combines the members, and takes
   the member-count-weighted mean of the two centers.
3. `possible = min(k, number of distinct rows in X)`.
4. **Grow.** Loop:
   - Recenter every cluster on its members.
   - Stop if `len(clusters) >= possible`.
   - Find the point whose distance to its nearest center is largest. Stop if that
     distance is 0.
   - Otherwise remove the point from its cluster and add a singleton cluster
     `{id: max_id + 1, members: [pid], center: point}`.

Participants who are new since the last update are not added as members during the
warm start. The first Lloyd step assigns them. The warm start never reduces the
cluster count.

**Lloyd loop:**

```
iters_left = max_iters
loop:
    new = step(clusters)
    if iters_left == 0 or same_clustering(clusters, new): return new
    clusters = new; iters_left -= 1
```

- `step`: clear members, assign each point to its nearest center, **drop empty
  clusters**, and move each center to the mean of its members.
- `same_clustering`: sort both center lists lexicographically, zip them (which
  truncates to the shorter list), and return true if every pair is less than 0.01
  apart.
- Sort the result by id.

### Group level (context, needed for the parity test)

- Points are base-cluster centers, weighted by member count. The weights only enter
  the center means. Assignment is still to the nearest center.
- Candidate k is `2..min(5, 2 + floor(n_base / 12))`.
- Each k warm-starts from the previous clustering for that k.
- Group k-means effectively runs **20** iterations, the Clojure default. It passes
  `:cluster-iters`, a key that `kmeans` never reads. Base clustering had the same bug
  until polis commit `e07aec5ac` (Dec 2017).
- k is chosen by silhouette over distances between base-cluster centers,
  **unweighted**. A singleton cluster contributes 0.
- The k-smoother switches to a new k only after it has been best for 4 updates in a
  row. It can't be replayed from one snapshot, so force k the way the small test does.
- Group members are base-cluster ids. Expand them to pids with the existing
  `create_bidirectional_id_maps` in `reddwarf/utils/polismath.py`.

## Why not reuse `PolisKMeans` (sklearn) for this

`PolisKMeans` subclasses `sklearn.cluster.KMeans`, which differs from the Clojure
code in ways that change results:

| | Clojure | sklearn `KMeans` |
|---|---|---|
| Empty cluster | dropped, so k shrinks | moved to a far-away point, so k stays fixed |
| Convergence | every center moves < 0.01 (absolute) | `tol` scaled by the data's variance |
| Cluster ids | stable across updates, can exceed k | positional 0..k-1 |
| Membership state | carried across updates | none |
| `polis` init | first distinct rows in data order | `np.unique`, which sorts lexicographically |

Base clustering needs a small numpy Lloyd implementation that owns ids and members.
The group level can use the same function with weights. That keeps the empty-cluster
and convergence rules identical at both levels.

`PolisKMeansDownsampler` and `BestPolisKMeans` stay as they are. They're useful for
experiments, but they aren't Polis-faithful.

## Proposed API

```python
# reddwarf/utils/clusterer/polis_kmeans.py  (new; pure numpy, no sklearn)


@dataclass
class Cluster:
    id: int
    members: list[ParticipantId]  # or base-cluster ids at the group level
    center: NDArray  # shape (2,)


def polis_kmeans(
    X: NDArray,
    row_ids: Sequence,
    k: int,
    *,
    last_clusters: list[Cluster] | None = None,
    weights: Mapping | None = None,
    max_iters: int = 20,
) -> list[Cluster]: ...


def base_clusters_from_polismath(
    math_data: dict, *, flip_x=True, flip_y=True
) -> list[Cluster]:
    """Parse the column-wise `base-clusters` export (id/members/x/y) into warm-start state."""


def select_in_conv(
    raw_vote_matrix, n_cmts, prev_in_conv=(), *, threshold=7, greedy_n=15
) -> set: ...
```

Pipeline wiring is opt-in through a new keyword, for example
`run_pipeline(..., base_clusters="polis", last_base_clusters=...)`. The result gains
`base_clusters` and a `participant → base-cluster id` column in `participants_df`.

Exact names are open. Two things are not: it is off by default, and it returns
typed `AnalysisInsufficientData` results the same way the existing k-means paths do.

## Implementation slices

Each slice is a separate PR with its own check.

1. **`polis_kmeans` core** (cold start + Lloyd loop + empty-drop + convergence rule).
   Unit tests: hand-built 2-D points covering duplicate points, an empty cluster
   being dropped, convergence within 0.01, and `max_iters=0` running exactly one step.
2. **Warm start** (safe recenter, merging identical centers, outlier splitting).
   Unit tests: members missing from `X`, all clusters vanishing, two clusters with
   identical centers, and growth up to `min(k, distinct rows)` with new ids
   continuing from `max_id + 1`.
3. **`base_clusters_from_polismath` + `select_in_conv`.** Test against the fixtures:
   parsed counts match `count`, and `select_in_conv` with the exported `in-conv` as
   `prev_in_conv` returns exactly that set.
4. **Base-cluster parity test** (the first real check). On both medium fixtures, run
   `polis_kmeans(k=100, last_clusters=exported, max_iters=100)` on Red-Dwarf's
   projections. Assert that membership sets per id match the export and that
   centers match `x`/`y` within tolerance. If this fails, debug before going further.
5. **Group level on base centers.** Weighted `polis_kmeans`, `max_iters=20`, k forced
   to the exported group count, and init from the exported `group-clusters` centers.
   Expand to pids. Assert labels match.
6. **Pipeline wiring + unskip `test_run_clustering_real_data_medium`.** Reuse the
   small test's checks for repness, consensus and priorities.
7. **Optional follow-ups:**
   - A silhouette k search over 2..`max_k_fn` using Polis's unweighted, singleton-is-0
     rule. Red-Dwarf's `calculate_kmeans_silhouette_score` returns -1 for any
     singleton, so this would be a separate policy.
   - The k-smoother as an explicit state object.
   - README update: base clustering is available for parity, and display buckets
     remain the planned visualization feature.

## Risks and open questions

- **Projection drift.** Parity in slice 4 assumes Red-Dwarf's projections match the
  export. That already holds in the small tests after sign flips. If medium fixtures
  drift slightly, the nearest-center assignment can change near boundaries. Report
  the boundary cases rather than loosening the assertion.
- **Snapshot vs history.** Warm-starting from the export tests "one more update on
  converged state". It doesn't test that Red-Dwarf would build the same clusters
  from vote history. Replaying history needs time-ordered votes and a PCA at each
  step, and is out of scope.
- **Where state lives.** Red-Dwarf is stateless per call today. Passing
  `last_base_clusters` and `prev_in_conv` in, and returning them out, keeps it that
  way. Is that the API we want, or should a session object hold the state?
- **The `:cluster-iters` bug.** Mirroring it by default (20 group iterations) matches
  current Polis. Should a flag offer the configured 100?
- **Clojure `safe-rowname-subset` bug.** In `named_matrix.clj:258-265` it filters names
  and then subsets with the unfiltered list, so the filtering does nothing. The
  Python port should filter for real. That only differs from Clojure if a stored
  member is missing from the matrix, and Clojure would likely fail in that case
  anyway. This is unverified.

## References

- Polis Clojure: `math/src/polismath/math/clusters.clj` (`init-clusters`,
  `clean-start-clusters`, `cluster-step`, `kmeans`, `silhouette`),
  `math/src/polismath/math/conversation.clj` (`:in-conv`, `:base-clusters`,
  `max-k-fn`, `:group-k-smoother`).
- History: base clusters started as client-side display buckets (Jan 2014). They
  moved server-side as k-means with `:base-k 100` in Feb 2014 (polis `6bfc098c9`,
  `7cbc89e11`). Warm start and grow/shrink date from Mar 2014 (`f4a6c0661`,
  `176ac68fc`, `2380bf483`). The `in-conv` threshold dates from May 2014
  (`7e3a531bb`), and `max-k` 5 with `n/12` from Oct 2014 (`5dc04d08e`). The commits
  don't say why k is 100.
