# Plan: two-stage base-clustering estimator for the Polis-compatible pipeline

## Status

Implemented (2026-12-09), apart from the manual frontend check. See "Decisions" and
"Results" at the end. This is the third plan on this topic:

- [`polis-base-clustering.md`](polis-base-clustering.md) ports the Clojure k-means
  exactly, including its state between runs. That's too much work for what we need now.
- [`polis-base-clustering-revised.md`](polis-base-clustering-revised.md) exports
  display-only buckets from either pipeline after the analysis is done. It runs in the
  opposite order to Polis.

This plan only covers the **Polis-compatible pipeline with PCA**, which narrows the
scope. That pipeline is meant to keep stock Polis's approach, so the right model is
the order Polis uses: participants → base clusters → groups. The revised plan's
output contract table (`base-clusters`, `group-clusters`, `votes-base`, `bidToPid`)
still applies and isn't repeated here.

## Context

A downstream integrator is building a math server on Red-Dwarf and needs Polis
`math_main` JSON that includes `base-clusters`. Today they pass opinion groups off as
base clusters, so each group draws as one dot. They don't need numbers that match
Polis exactly.

Red-Dwarf's Polis pipeline currently finds groups straight from participant
projections. For conversations with 100 participants or fewer, the result is the
same as Polis: each participant is effectively its own base cluster. Above 100,
Polis assigns groups through base clusters and Red-Dwarf doesn't. That's why
`test_run_clustering_real_data_medium` is skipped (`reddwarf/implementations/base.py:630`).

## What Polis does

From `compdemocracy/polis` `math/src/polismath/math/conversation.clj`. Defaults are
at lines 144–151: `base-k 100`, `max-k 5`, `base-iters 100`, `group-iters 100`,
`group-k-buffer 4`.

| Step | Clojure | Notes |
|---|---|---|
| Base clusters | `:base-clusters` (400–407) | k-means with k=`base-k` on the PCA projections of `in-conv` participants. Warm-starts from the last run's base clusters (`:last-clusters`). Output sorted by `:id`. |
| Weights | `:base-clusters-weights` (417–423) | Each base cluster is weighted by its member count. |
| Group candidates | `:group-clusterings` (429–442) | For each k from 2 to `max-k-fn`, weighted k-means on the **base-cluster centers**. Warm-starts per k. |
| k cap | `max-k-fn` (271–274) | `min(max-k, 2 + n_base // 12)`. |
| Choosing k | `:group-clusterings-silhouettes` (445–447) | Silhouette on distances between base-cluster centers (`bucket-dists`), **unweighted**. |
| Smoothing k | `:group-k-smoother` (451–468) | The best k only takes over after winning `group-k-buffer` (4) runs in a row. |
| Membership | `:group-clusters` (471–474) | Group `members` are base-cluster ids. A participant's group is the group of their base cluster. |

Subgroup clustering (480–560) follows the same pattern one level down. The server
strips `subgroup-*` before serving it (`server/src/utils/pca.ts:551-553`), so it's out
of scope.

## Decision (proposed)

Add a composite sklearn estimator that does base clustering and then group
clustering, and expose it as an **opt-in** clusterer for the Polis-compatible
pipeline.

- Group memberships change for conversations with more than `base-k` participants.
  That moves them **toward** Polis, but it's still a change in output for existing
  callers. It's opt-in for now, per the "never break legacy APIs" rule. Once it has
  been compared on real conversations, we can consider making it the default for the
  Polis pipeline.
- **Stateless.** Warm starts and the k-smoother depend on earlier runs, and
  `run_pipeline` keeps no state between runs. Both are deferred (see "Later").
- The `math_main` keys come straight from the estimator's fitted attributes, through
  a thin serializer.

## Estimator

```python
# reddwarf/sklearn/cluster.py


class PolisBaseClusteredKMeans(BaseEstimator, ClusterMixin):
    def __init__(
        self,
        n_base_clusters: int = 100,
        k_bounds: list[int] | None = None,  # default [2, 5]
        init: InitStrategy = "polis",
        init_centers: ArrayLike | None = None,  # seeds the group step, as today
        random_state: int | None = None,
    ): ...

    def fit(self, X, y=None) -> "PolisBaseClusteredKMeans": ...

    # Fitted attributes
    base_labels_: NDArray  # (n_participants,) base-cluster index per participant
    base_cluster_centers_: NDArray  # (n_base, 2), in base-id order
    base_counts_: NDArray  # (n_base,) members per base cluster
    base_group_labels_: NDArray  # (n_base,) group per base cluster
    labels_: NDArray  # (n_participants,) = base_group_labels_[base_labels_]
    cluster_centers_: NDArray  # group centers (weighted mean of base centers)
    best_k_: int
    best_score_: float
    group_estimator_: PolisKMeans
```

How `fit` works:

1. **Base step.** `k_base = min(n_base_clusters, number of distinct points in X)`.
   Fit `PolisKMeans(n_clusters=k_base, init=self.init, random_state=...)`. Drop empty
   clusters and re-index so ids are `0..n_base-1` with no gaps.
2. **Group step.** For each k in `k_bounds`, capped by
   `min(k_bounds[1], 2 + n_base // 12)` and by `n_base`:
   - fit `PolisKMeans(n_clusters=k)` on `base_cluster_centers_` with
     `sample_weight=base_counts_`;
   - score it with `calculate_kmeans_silhouette_score` on the base centers,
     **unweighted**, which matches Polis.

   Keep the best k. This has to be an explicit loop: `GridSearchNonCV`'s scorer calls
   `fit_predict(X)` and can't pass `sample_weight`.
3. **Propagate.** `labels_ = base_group_labels_[base_labels_]`.

When `n <= n_base_clusters` and all points are distinct, step 1 is the identity. The
groups should then match today's Polis pipeline, apart from the weighting, which is
all 1s. A test should pin that down.

`labels_` is the only attribute the pipeline reads (`base.py:283`), so nothing after
the clusterer changes.

### `PolisKMeansDownsampler`

Its `transform` returns the cluster centers no matter what `X` is passed in, so it
can't be used as a step in an sklearn `Pipeline`: it changes the number of rows and
has no way to map labels back. Keep it importable (no API break). Point its docstring
at the new estimator. Optionally, implement the new estimator's base step with it.

## Pipeline wiring

- `run_clusterer` (`reddwarf/utils/clusterer/base.py`): add a new `ClustererType`
  value, e.g. `"polis-base-kmeans"`. It builds the estimator with the same
  `force_group_count` / `max_group_count` → `k_bounds` mapping as `"kmeans"`. It
  reads `n_base_clusters` from `clusterer_kwargs` (default 100). Keep the
  unused-kwargs warning for unrecognized keys.
- Add the estimator to `ClustererModel`.
- `reddwarf/implementations/polis.py`: no signature change. Callers opt in with
  `clusterer="polis-base-kmeans"`.
  - Open question: should `run_clustering` also accept a `base_clusters: int | None`
    shortcut?
- Check that the insufficient-data checks and the candidate-k path
  (`candidate_group_counts`, `_run_kmeans_on_pca_projection`) behave sensibly. The
  candidate path is easiest to leave on plain `"kmeans"` at first, and to raise
  clearly if both are requested.

## Export

```python
# reddwarf/exporters/polis_math.py  (or next to data_exporter.py)

def to_polis_base_cluster_keys(
    result: PolisClusteringResult,   # result.clusterer is a PolisBaseClusteredKMeans
    *, flip_x: bool = False, flip_y: bool = False,
) -> dict:  # {"base-clusters", "group-clusters", "votes-base", "bidToPid"}
```

- It reads the estimator's attributes plus `participants_df` / `raw_vote_matrix`.
- It follows the output contract and invariants in the revised plan: parallel arrays
  sorted by id; `S` counts all votes, passes included; unclustered participants are
  in no bucket; sign convention matches the `pca` block.
- Group `members` are base ids. This is native here, not built afterwards.
- If `result.clusterer` isn't the base-clustered estimator, raise.
  - Open question: should it fall back to one bucket per participant? That's
    equivalent for small conversations.

## Implementation slices

1. **Estimator, base step and propagation.** Unit tests:
   - `labels_` has one entry per row of X;
   - every participant is in exactly one base cluster;
   - every base cluster is in exactly one group;
   - no empty base clusters, and ids have no gaps;
   - two runs with the same `random_state` give identical output;
   - `n < n_base_clusters` and duplicate points both work.
2. **Group step.** Unit tests:
   - the `max-k-fn` cap is applied;
   - weights matter: a synthetic case where weighted and unweighted runs pick
     different centers;
   - the silhouette runs on the base centers;
   - with `n <= 100` and distinct points, groups match the current `"kmeans"` path.
3. **Pipeline opt-in.** `run_clustering(..., clusterer="polis-base-kmeans")` runs end
   to end on the small and medium fixtures. The default output is unchanged: the
   existing tests pass untouched.
4. **Comparison with Polis on the medium fixture.** Measure how well groups agree with
   the fixture's `math-pca2.json`, e.g. adjusted Rand index on participant groups, or
   the overlap of base-cluster memberships. Record the number. Polis's warm-start
   history isn't available, so exact parity isn't expected. Decide whether
   `test_run_clustering_real_data_medium` can be unskipped with a tolerance, or should
   stay skipped with an updated reason.
5. **Serializer.** Covered by the contract tests in the revised plan's slice 2, plus a
   shape-only check against `math-pca2.json`.
6. **Manual frontend check.** Load the output in the Polis participation and report
   frontends or the integrator's frontend. Dots should draw, be colored by group, and
   a participant's own dot should resolve. A screenshot in the PR is enough.
7. **Docs and CHANGELOG.**
   - README "Base clusters and eventual display buckets": explain that the Polis
     pipeline can now base-cluster like Polis (opt-in), and that the Agora pipeline
     still clusters participants directly.
   - CHANGELOG: append the entry at the bottom of its section.

## Later (deferred)

- **Warm starts.** Accept the previous run's base centers, and the group centers for
  each k, through `init_centers`-style params, so a live math server gets stable bids
  and dot positions between recomputes. This is Polis's `:last-clusters`.
- **k-smoother.** Accept and return `{last_k, last_k_count, smoothed_k}` so the caller
  can carry it between runs (`group-k-buffer`).
- **Exact Clojure k-means.** If numeric parity ever matters, swap the inner k-means
  for the pure-numpy port in [`polis-base-clustering.md`](polis-base-clustering.md)
  behind the same estimator.

## Alternatives considered

- **Display-only buckets after the analysis** (the revised plan). Least work, and it
  doesn't change memberships. But it runs in the opposite order to Polis and brings
  the Polis pipeline no closer to Polis. It's still the right shape if the Agora
  pipeline ever needs `base-clusters`, and its serializer contract is reused here.
- **An sklearn `Pipeline` with `PolisKMeansDownsampler` as a step.** Doesn't work:
  pipeline steps can't change the number of rows and then map labels back to the
  original rows.
- **Full Clojure port with state** (the original plan). Deferred as above.

## Decisions (2026-12-09)

- **API:** `run_clustering(..., base_clusters=True)`, not a new clusterer name.
  `run_clusterer` takes the same flag. It's added after `candidate_group_counts` so
  existing positional calls don't shift. It raises with `candidate_group_counts`,
  with non-kmeans clusterers, and in the Agora pipeline.
- **Base cluster count:** fixed at 100 in the pipeline. The estimator still takes
  `n_base_clusters`.
- **Not the default**, now or later.
- **Serializer:** `reddwarf.utils.polismath.to_polis_base_cluster_keys(result,
  flip_x=, flip_y=)`. Without base clustering, each clustered participant is its own
  base cluster.
- **Initialization:** with `init="polis"`, both stages start from the first distinct
  rows in input order (base-id order for the group stage). That's Polis's
  `init-clusters`, not `PolisKMeans`'s sorted-unique "polis" strategy. The estimator
  also takes `base_init_centers`, for seeding from a previous run's base clusters.
- **Silhouette:** the plain silhouette over base centers, where a singleton cluster
  scores 0, as in Polis. Red-Dwarf's shared scorer
  (`calculate_kmeans_silhouette_score`) scores any k that produces a singleton
  cluster as -1, which picked the wrong k here.

## Results (2026-12-09)

### Against Polis's Clojure, cold start on identical inputs

Polis's `polismath.math.clusters` functions were run from scratch on our PCA
projections for the two fixtures above 100 participants. The script and its output
are in `tests/fixtures/polis-clojure-cold-clustering/`. The steps follow
`conversation.clj` from `:base-clusters` to `:group-clusterings-silhouettes`.

`PolisBaseClusteredKMeans` matches the Clojure exactly on both fixtures:
- the same base-cluster memberships;
- the same group memberships for every k from 2 to 5;
- the same silhouettes, to floating-point precision;
- the same chosen k.

`test_polis_base_clustered_kmeans_matches_polis_clojure` pins this down.

Getting there took two changes to the group stage. Before them, group ARI against
the Clojure was between -0.01 and 0.62 on the largest fixture, and the chosen k was
wrong:
- start from the first distinct base centers in id order, not sorted order;
- use the plain silhouette, where a singleton cluster scores 0.

The Clojure stops at a center-movement threshold of 0.01 and at most 20 iterations,
and sklearn's stopping rules are different. That didn't change any result here.

### Against Polis's saved output

Fixtures: `above-100-ptpts` (the largest available: 267 participants, 208 clustered,
Polis k=4) and `150ptpt-3gp-no-strict-no-meta` (121 clustered, Polis k=3). PCA
projections match Polis exactly, up to axis sign. "Matched" is the share of
participants in the same group as Polis.

"Fully cold" means no seeds from Polis. That's the realistic case for an integrator
running Red-Dwarf on its own.

| | `above-100-ptpts` | `150ptpt-…` |
|---|---|---|
| prior pipeline, fully cold | k=5, ARI 0.675, 86.5% | k=2, ARI 0.201, 66.1% |
| `base_clusters=True`, fully cold | **k=4, ARI 0.931, 97.6%** | **k=3, ARI 0.983, 99.2%** |
| prior, seeded with Polis's group centers, k chosen | k=5, 94.2% | k=3, 100% |
| `base_clusters=True`, seeded with Polis's group centers, k chosen | k=4, 98.1% | k=3, 100% |
| prior, seeded, k forced | 98.6% | 100% |
| `base_clusters=True`, seeded, k forced | 98.1% | 100% |

The remaining gap to Polis comes from Polis's history: it warm-starts both stages
from the previous run, and its k-smoother only switches k after 4 runs in a row.
The cold-start algorithm itself matches the Clojure exactly.

Other checks:
- Seeding with Polis's final base and group centers gives 100%, but that's close to
  circular: starting at a finished k-means result leaves memberships unchanged. It
  only checks the projections, the participant → base → group mapping and the
  weighting. `test_base_clusters_consistent_with_polis_when_seeded` covers those.
- Weighting is confirmed from Polis's saved output alone. On both fixtures above 100
  participants, each Polis group center equals the count-weighted mean of its base
  centers (error 4e-16). The unweighted mean is off by 0.54 and 0.18.
- `to_polis_base_cluster_keys` matches Polis's `base-clusters` coordinates,
  `votes-base` tallies and group memberships, per participant, on the small fixture.

Seeding from a previous `math_main` would need more than base seeds. It would also
need the group centers for each k and the k-smoother state.
