# Plan: display-only buckets exported as Polis `base-clusters`

## Status

Proposed (2026-12-08). Not implemented. This replaces
[`polis-base-clustering.md`](polis-base-clustering.md), which proposed a Polis-faithful
computational base-clustering stage. That approach is now listed under
"Alternatives considered" below.

## Context

A downstream integrator is building a math server on Red-Dwarf that runs alongside
the Polis math server for a while. It writes the Polis `math_main` JSON so that the
existing Polis participation and report frontends, and other frontends that read
the same format, keep working. Those frontends draw participants as **base
clusters**. Without them, the integrator currently passes Red-Dwarf's opinion groups
off as base clusters, so each group shows up as a single dot.

The integrator doesn't need results that match Polis exactly. They need:

- a `base-clusters` structure the frontends accept;
- fewer points to draw for large conversations, since drawing every participant
  gets crowded with a few thousand of them.

The maintainers decided not to add a computational base-clustering stage. Stock
Polis groups its ~100 base-cluster centers instead of the participants, which mixes
display concerns into the analysis, can blur distinctions between participants, and
isn't needed for performance at the sizes tested so far. Red-Dwarf keeps finding
opinion groups straight from participant projections. This matches the README's
"Base clusters and eventual display buckets" section.

## Decision (proposed)

Add a reusable exporter that:

1. takes a finished clustering result, from either the Polis-compatible or the
   Agora enhanced pipeline;
2. splits each opinion group into **display buckets**;
3. emits the Polis `math_main` keys that refer to base clusters.

It must **not** change group memberships, PCA, or any statistic. Buckets exist only
for display, and each one sits inside exactly one group.

## Output contract (what the Polis frontends read)

Field shapes come from `compdemocracy/polis` `docs/pca.md`, and how they're consumed
comes from the client and server code cited below.

| Key | Shape | Notes |
|---|---|---|
| `base-clusters` | `{"id": [bid], "x": [..], "y": [..], "count": [..], "members": [[pid..]..]}` | Column-wise. The arrays are parallel and sorted by `id`. |
| `group-clusters` | `[{"id": gid, "center": [x, y], "members": [bid..]}]` | **Members are bucket ids, not pids.** |
| `votes-base` | `{tid: {"A": [..], "D": [..], "S": [..]}}` | Each array position is a position in `base-clusters.id`, not a bid. `S` counts all votes, passes included. |
| `bidToPid` (served separately, from `math_bidtopid`) | `[[pid..]..]` | Same order as `base-clusters.id`. |

How the frontends depend on these:

- The participation client counts participants as `sum(base-clusters.count)`
  (`client-participation/js/stores/polis.js:633-634`).
- The participation client and the server turn array positions into bids through
  `base-clusters.id` (`polis.js:1381-1390`, `server/src/routes/math.ts:307`,
  `server/src/utils/participants.ts:35-40`). Any misalignment puts a participant's
  own dot in the wrong bucket.
- The report finds a bucket's group by searching `group-clusters[].members` for the
  bid (`client-report/src/util/graphUtil.js:80-90`).

Invariants for the exporter:

- Every clustered participant is in exactly one bucket.
- Every bucket is in exactly one group's `members`.
- All arrays are aligned in `base-clusters.id` order.
- Participants who were left out of clustering (below the vote threshold) are in
  **no** bucket. This matches Polis, where they aren't in `in-conv`.
- The consequence is that the frontends show the clustered count as the participant
  count. That is the same behavior as stock Polis (compare Red-Dwarf issue #103).
- Bucket `x`/`y` must use the same sign convention as the `pca` block in the same
  JSON. `reddwarf/utils/polismath.py` already flips signs between Red-Dwarf and
  Polis coordinates, and the exporter has to match whatever the integrator uses for
  `pca`.

## Bucketing method

For each group `g` with `n_g` clustered participants:

1. **Budget.** Split a total of `B` buckets (default 100, matching Polis's cap) in
   proportion to group size: `k_g = round(B * n_g / N)`.
   - Clamp each `k_g` to `[1, distinct points in g]`.
   - If rounding pushes the total over `B`, remove buckets from the largest groups.
2. **Cluster.** Run k-means with `k_g` on the group's participant `x`/`y`, using
   `PolisKMeans` with a fixed `random_state` so output is deterministic. Exact Polis
   k-means behavior isn't needed here. If `n_g <= k_g`, each distinct point becomes
   its own bucket.
3. **Assemble.**
   - Bucket center: the mean of its members.
   - `count`: the number of members.
   - Ids: give bids `0..` in group order, then by center inside each group. This
     keeps the output deterministic for a given input.
4. **Derive the vote keys.**
   - `votes-base`: tally the raw vote matrix by bucket.
   - `group-clusters[].members`: the group's bids.
   - `group-clusters[].center`: the mean over the group's participants.
   - `bidToPid`: the `members` arrays.

Small conversations (`N <= B`) can use one bucket per distinct point. That's the
closest match to how Polis looks below about 100 participants.

## Proposed API

```python
# reddwarf/exporters/polis_math.py  (new module; name open)

def build_display_buckets(
    participants_df: DataFrame,       # needs x, y, to_cluster, cluster_id
    *, max_buckets: int = 100,
    random_state: int = 0,
) -> list[DisplayBucket]: ...        # {id, group_id, members, center}

def to_polis_base_cluster_keys(
    buckets: list[DisplayBucket],
    raw_vote_matrix: DataFrame,
    *, flip_x: bool = False, flip_y: bool = False,
) -> dict:  # {"base-clusters", "group-clusters", "votes-base", "bidToPid"}
```

The exporter reads `participants_df` only, so it works with both pipelines and
doesn't touch `run_pipeline`. It should live next to `data_exporter.py` or in a new
`reddwarf/exporters/` package.

## Implementation slices

1. **`build_display_buckets`.** Unit tests:
   - every clustered pid lands in exactly one bucket, and no unclustered pid does;
   - every bucket's members share one `cluster_id`;
   - the bucket count is at most `max_buckets` and at least the number of groups;
   - the output is identical across two runs;
   - groups with fewer distinct points than their budget work;
   - with `N <= B`, there is one bucket per distinct point.
2. **`to_polis_base_cluster_keys`.** Unit tests:
   - arrays are parallel and sorted by `id`;
   - `sum(count)` equals the number of clustered participants;
   - `votes-base` totals per comment equal the raw vote counts over clustered
     participants;
   - each bid appears in exactly one group's `members`;
   - a `bidToPid` → `base-clusters.id` round trip recovers each pid's bid.
3. **Fixture check against real `math_main`.** Use a medium fixture
   (`tests/fixtures/above-100-ptpts`). Export with the fixture's own groups and check
   that the output has the same key shapes and types as the fixture's
   `math-pca2.json`. Check shape, not values.
4. **Manual frontend check.** Load the output in the Polis participation and report
   frontends, or the integrator's frontend, and confirm that dots draw, are colored
   by group, and that a participant's own dot resolves. A screenshot in the PR is
   enough.
5. **Docs.** Update the README section "Base clusters and eventual display buckets"
   to point at the exporter and repeat that buckets are display-only.

## Alternatives considered

### Polis-faithful computational base clustering (the original plan)

Reproduce the Clojure behavior:

- base k-means over eligible participants with k=100;
- a warm start that carries over between updates;
- weighted group k-means on the base centers.

- Pros: it could unskip `test_run_clustering_real_data_medium` and allow comparisons
  against Polis on conversations with more than about 100 participants.
- Cons: it adds a second computational stage that changes group memberships. It
  needs its own k-means, since sklearn handles empty clusters and convergence
  differently. It needs state carried between calls. And it reproduces a method the
  maintainers consider worse than clustering participants directly.
- Declined for now. It could come back later for comparison only, separate from
  this exporter. The design notes are kept in
  [`polis-base-clustering.md`](polis-base-clustering.md).

### No buckets: draw individual participants

A zoomable map that draws each participant already exists
([polislike-human-cartography-prototype-v2](https://github.com/patcon/polislike-human-cartography-prototype-v2/)).

- Pros: no information is lost, and nothing new goes into Red-Dwarf.
- Cons: the Polis frontends read `base-clusters` and would need changes. Performance
  at the integrator's scale isn't verified.
- This is the better long-term route once the frontends are rebuilt. It doesn't help
  during the side-by-side period.

### One global k-means into 100 buckets, ignoring groups

- Cons: a bucket can contain participants from more than one group. That breaks
  `group-clusters[].members`, where each bucket must belong to exactly one group.
- Rejected.

## Open questions

- **Bucket id stability across updates.** A live math server recomputes repeatedly.
  With a cold start each run, bids and dot positions can jump between polls. Would
  that be noticeable during the side-by-side period?
  - If it would, a later slice could seed each group's k-means from the previous
    run's bucket centers. Groups can be relabeled between runs, so the seeds would
    have to be matched by member overlap.
- **Budget rule.** Proportional with a minimum of 1 is the proposal. Should small
  groups get a higher minimum so that their shape stays visible?
- **Where sign flipping lives.** Inside the exporter, as proposed, or entirely in
  the integrator's code that builds `math_main`?
- **Scope of the integrator's JSON.** Does the integrator need other keys that
  depend on base clusters, such as `subgroup-*`? The server strips `subgroup-*` from
  what it serves (`server/src/utils/pca.ts:551-553`), so probably not.
