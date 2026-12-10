# Changelog

## [Unreleased][] (YYYY-MM-DD)

### Fixes

- Restore Polis selector parity: preserve sufficient disagreement statements
  without a best-agree headline and populate `n-agree` from the original agree
  count rather than the direction-dependent `n-success`.
- Add regression tests for those port defects and characterization tests for
  upstream's best-agree, direction-tie, and no-directional-vote fallback quirks.
  These legacy quirks remain unchanged; Agora's selection and consensus
  algorithms are not modified.
- Replace the old Git-pinned requests-cache with a maintained release and constrain
  the documentation highlighter on Python 3.10 to its compatible API.
- Preserve unavailable statement moderation as `None` instead of rejecting public
  API responses or inventing a moderation decision. Strict moderation processing
  requires known statuses.
- Supplement CSV metadata without discarding CSV statements or moderation fields
  omitted by the public API. Update live compatibility checks for additive math
  fields and the unsupported upstream importance-vote export column.
- Correct `PolisRepnessStatement`, `PolisConsensusStatement`, and the consensus
  result types to use the kebab-case keys (`n-success`, `repful-for`, ...) that
  the data actually carries, matching Polis output.
- Skip silhouette scoring when a clusterer has no labels, and only plot initial
  center guesses for k-means clusterers.
- Agora's ranked representative and consensus statements now break effect-size
  ties by statement order. Tie order previously depended on the platform's numpy
  sort, so the cram snapshot failed on some machines.
- Support Python 3.14: `Vote` and `Statement` failed to build because their
  `datetime` field shadowed the `datetime` type under lazy annotation evaluation.

### Changes

- Re-add Agora implementation with statistical improvements over Polis.
  - Benjamini-Hochberg FDR control for statement selection (replaces heuristic `pick_max`).
  - Simes' p-value combination for repness (valid under positive dependence between probability and representativeness tests).
  - Effective agreement GAC: `prod(pa*(1-pd))^(1/n)` penalizes divided groups (replaces raw `prod(pa)^(1/n)`).
  - Zero-vote filter: excludes statements with no votes from BH hypothesis count.
  - Shared `apply_bh_with_vote_filter()` helper for modular BH computation.
- Add `agora-demo.ipynb` notebook as recommended quickstart.
- Document Agora implementation in API reference.
- Position Agora as the recommended default pipeline in README.
- Return typed insufficient-data outcomes when projected participants cannot form
  the requested k-means groups. Candidate batches reuse PCA and preserve feasible
  group counts; automatic group search is capped by projected diversity.
- `run_kmeans_on_pca_projection()` now returns `AnalysisSuccess` or
  `AnalysisInsufficientData`, matching `run_pipeline()`. On success, access the
  clustering payload through `.result`.
- Type-check the `reddwarf` package and its tests with
  [ty](https://docs.astral.sh/ty/) via `make typecheck`, enforced in CI.
- Split `format_comment_stats()` into typed `format_repness_stats()` and
  `format_consensus_stats()` helpers. `format_comment_stats()` still dispatches.
- `ConsensusStatement` and `ConsensusResult` in `reddwarf.utils.consensus` are now
  aliases of `PolisConsensusStatement` and `PolisConsensus`.
- `run_pipeline()` (base, Polis, Agora) and `run_clustering()` now have typing
  overloads: the result is typed as a single clustering result when
  `candidate_group_counts` is unset, and as `KMeansCandidatesResult` when set.
- ID parameters such as `mod_out_statement_ids` and `keep_participant_ids` are
  typed as `Sequence[Id]` (`Id = int | str`, in `reddwarf.types`), reflecting
  existing support for string IDs.
- `run_pca()` is typed to return a fitted `PCA` and non-optional statement
  projections.
- `z_to_pvalue()` has overloads: scalar in, scalar out; array in, array out.
- Unknown reducer names now raise a `ValueError` listing the valid choices.
  `run_reducer()` and `run_pipeline()` previously failed with an unrelated
  `UnboundLocalError`; `get_reducer()` silently fell back to PCA.
- Passing `clusterer_kwargs` with the `kmeans` clusterer now emits a `UserWarning`,
  since those arguments are ignored. Behavior is otherwise unchanged.
- Raise minimum dependency versions to ones the test suite passes on:
  `scikit-learn>=1.5.0` (was 1.1.0), `pydantic>=2.0` (was 1.10.0), and
  `requests-ratelimiter>=0.4.1` (was 0.4.0). The old minimums failed on import
  or in k-means.
- Add opt-in Polis-style base clustering to the Polis-compatible pipeline with
  `run_clustering(..., base_clusters=True)`, via the new `PolisBaseClusteredKMeans`
  estimator. Participants are grouped into up to 100 base clusters, and opinion
  groups are found from the base-cluster centers weighted by member count, as in
  Polis. Started from scratch, it matches Polis' Clojure clustering exactly on the
  same projections. Polis' warm start and group-count smoothing between runs aren't
  reproduced. The default is unchanged.
- Add `polismath.to_polis_base_cluster_keys()` to export the `base-clusters`,
  `group-clusters`, `votes-base` and `bidToPid` keys read by Polis-compatible
  frontends. Without base clustering, each participant is its own base cluster.
- Add `PolisClojureKMeans`, a k-means that matches Polis' Clojure `kmeans` from a
  cold start, including dropping empty clusters, its stopping rule, and the
  floating-point details of its distances, tie-breaking and means.
  `PolisBaseClusteredKMeans` uses it for both stages when `init="polis"` (the
  default), which makes it match Polis on real conversations where clusters empty.

### Chores

- Add CLAUDE.md for Claude Code guidance. ([#115][])
- Add cram snapshot tests for Agora pipeline output.
- Add Polis vs Agora selection comparison to cram snapshot.
- Run cram snapshot tests in CI, and add `make check` (lint, types, unit and cram
  tests) as the one command to run before finishing work.
- Give every skipped test a reason.
- Move shared pytest fixtures into `tests/conftest.py`, and remove unused test
  imports that the old blanket lint exemption was hiding.
- Configure pytest in `pyproject.toml`: strict markers and config, strict xfail,
  and warnings as errors (expected warnings are declared per-test).
- Replay Polis API responses in tests from a recorded cassette (pytest-recording),
  and block network access in tests. Add `make test-record` and `make test-live`,
  and a weekly CI job that runs the network tests against live Polis.
- Test on every supported Python, 3.10 through 3.15, and add Python version
  classifiers and a README badge listing them.
- Add a CI job that tests at the lowest allowed dependency versions.
- Enable branch coverage.
- Define dev dependencies once: the `dev` dependency group now points at the
  `[all,dev]` extras instead of repeating them.
- Update GitHub Actions to current major versions.
- Add tests for `PolisKMeansDownsampler`, `SparsityAwareScaler`'s pipeline
  capture and error paths, `get_statement_repful_for()`, and the plotting and
  printing helpers in `data_presenter`. Coverage rises from 87% to 94%.
- Add real-data tests against real Polis conversations, kept out of the repo. A
  monthly workflow downloads the conversations in `tests/real_data/conversations.toml`
  (CSV export and JSON API), runs Polis' Clojure clustering on our projections, and
  publishes a `real-data-snapshot` prerelease asset. `make test-real-data` checks
  our PCA and clustering against it, weekly and on PRs touching the library, and
  `make test-real-data-report` compares our groups with Polis' saved groups.
- Run scheduled CI jobs in the early morning, Pacific time.

   [#115]: https://github.com/polis-community/red-dwarf/pull/115

## [0.4.0][] (2026-01-19)

### Changes

- Add `select_consensus_statements()` function, and wire into Polis implementation.
- Allow `calculate_comment_statistics()` to work without groups/labels.
- Generalize `format_comment_stats()` to work for group and consensus statements.
- Add `select_representative_statements()` to PolisClusteringResult as `repness` key.
- Rename arg `pick_n` to `pick_max` in `select_consensus_statements()`, for clarity and consistency.
- Slight change to PolisRepness type, so group IDs now returned as ints.
- Add `print_selected_statements()` presenter for inspecting `PolisClusteringResult`.
- Add `print_consensus_statements()` presenter for inspecting `PolisClusteringResult`.
- Allow `pick_max` and `confidence` interval args to be set in `polis.run_clustering()`.
- Allow `get_corrected_centroid_guesses()` to unflip each axis if correction not needed.
- Abstracted reducer and clusterer algorithm support.
  - Added support for pacmap/localmap beyond PCA.
  - Added support for HDBSCAN clustering beyond KMeans.
  - Allow passing of arbitary params into reducer/clusterer.
- Remove support for `polis_legacy` implementation (PolisClient).
- Added disagree variant of group-informed-consensus. (`group-informed-consensus-disagree`)
- Brought `group-informed-consensus` metrics to top-level result object.
- Renamed `run_clustering` function to `run_pipeline` and created base pipeline implementation.
- Add option to generate_figure_polis to configure showing pid labels (`show_pids`).
- Remove deprecated methods from doc website.
- Remove deprecated modules from prior import paths.
- Avoid using dataframes in a few low level util function, in favour of numpy arrays.
- Rename `projected_{participants,statements}` to `{participant,statement}_projections` in run_pipeline results. Also coords keyed to ID, instead of dataframes.
- Remove agora implementation and tests. ([#73](https://github.com/polis-community/red-dwarf/issues/74))
- Migrate from reference HDBSCAN module (in `scikit-learn`) to full-featured HDBSCAN* package.
- Add dependency groups to avoid installing everything. ([#11](https://github.com/polis-community/red-dwarf/issues/11))
- Add support for statement and participant IDs to be strings. ([#92](https://github.com/polis-community/red-dwarf/pull/92))
- Added `BestPolisKMeans` estimator. ([#111](https://github.com/polis-community/red-dwarf/pull/111))

### Fixes

- Handle when `is-meta` and `is-seed` columns arrive in CSV import.
  [#55](https://github.com/polis-community/red-dwarf/issues/55)
- Handle loading comments data from API when `is_meta` missing in CSV import.
- Only pass unique labels into `generate_figure()` colorbar.
- bugfix: `clusterer_kwargs` and `reducer_kwargs` were not being pass through `run_pipeline()`.
- bugfix: Ensure `run_pipeline()` passes `random_state` to reducer.
- bugfix: Fix overly constrained versions from [#80](https://github.com/polis-community/red-dwarf/issues/80).
- bugfix: Ensure we don't crash when a participant ID in `keep_participant_ids` doesn't exist in vote matrix. ([#100](https://github.com/polis-community/red-dwarf/pull/100))
- bugfix: Relaxed `weight_x_32767` field to accept alternative responses (voxit server). ([#107](https://github.com/polis-community/red-dwarf/pull/107))

### Chores

- Update the release process instructions.
- Added `simulate_api_response()` test helper for easier comparison with polismath output.
- Bumped minimum supported Python version from 3.8 to 3.10. ([#94](https://github.com/polis-community/red-dwarf/pull/94))
- Added CI testing for all of Python 3.10, 3.13. ([#93](https://github.com/polis-community/red-dwarf/pull/93))
- Enforced a build of website and notebooks in pull requests. ([#96](https://github.com/polis-community/red-dwarf/pull/96))
- Added support for test fixtures that pull data from live polis convos. ([#98](https://github.com/polis-community/red-dwarf/pull/98))
- Added data loader to docs website. ([#101](https://github.com/polis-community/red-dwarf/pull/101))
- Sync'd sanity-check API tests with new Pol.is server response fields. ([#106](https://github.com/polis-community/red-dwarf/pull/106))
- Resolved deprecated method in HDBSCAN. ([#109](https://github.com/polis-community/red-dwarf/pull/109))
- Removed CloudflareBypassHTTPAdapter that is no longer necessary. ([#108](https://github.com/polis-community/red-dwarf/pull/108))
- Extracted `Exporter` class out of data_loader into data_exporter. ([#100](https://github.com/polis-community/red-dwarf/pull/110))
- Updated HDBSCAN to allow using scikit-learn >=1.8. ([#112](https://github.com/polis-community/red-dwarf/issues/112))
- Keep running CI even when one version of Python fails. ([#112](https://github.com/polis-community/red-dwarf/pull/114))


## [0.3.0][] (2025-04-29)

### Fixes

- Allow `is_strict_moderation` to be inferred from not just API data, but file data.
- Better handle numpy divide-by-zero edge-cases in two-property test. ([#28](https://github.com/polis-community/red-dwarf/pull/28))
- Fix bug where `vote_matrix` was modified directly, leading to subtle side-effects.
- Fix bug in `select_representative_statements()` where mod-out statements weren't ignored.

### Changes

- Fixed participant projections to map more closely to Polis with `utils.pca.sparsity_aware_project_ptpt()`.
- Add simple Polis implementation in `reddwarf.implementations.polis`.
- Add singular `polis_id` arg as recommended way to download (auto-detect `report_id` vs `converation_id`).
- Calculate group-aware consensus stats. ([#28](https://github.com/polis-community/red-dwarf/pull/28))
- Removed `scale_projected_data()` in `PolisClient` (now happens in `run_pca()`).
- Deprecate `PolisClient()`.
- Add `inverse_transform()` to `SparsityAwareScaler`.
- Add data loader support for local math data files.
- Add support to easily flip signs in `generate_figure()`.
- Modify `generate_figure()` to accept more effective args.
  - Use numpy args of `coord_data`, `coord_labels` and `cluster_labels`
    individually, rather than using DataFrames.
  - Allow passing extra `coord_data` beyond what's labelled.
- Add automatic padding to polis implementation when cluster centroid guesses are provided.
- Add `PolisKMeans` scikit-learn estimator with:
  - cluster initialization strategy matching Polis,
  - new `init_centers` argument with more versatility for being given more/less guesses than needed, and
  - new instance variable `init_centers_used_` to allow inspection of guesses used.
- Allow passing KMeans `init` strategy into `find_optimal_k()`.
- Remove `pad_centroid_list_to_length` helper function.
- Add `GridSearchNonCV` to find optimal K via silhouette scores.
- For interal util functions, replace `max_group_count` args with `k_bounds` for upper and lower k bounds.
- Add `PolisKMeansDownsampler` transformer to support base clustering.
- Update `get_corrected_centroid_guesses()` to also extract from base clusters.
- Remove extraneous return values from `PolisClusteringResult`.
- Add `data_presenter.generate_figure_polis()` for making graphs from PolisClusteringResult.
- Add `group_aware_consensus` dataframe to PolisClusteringResult of polis implementation.
- Add group statement stats to MultiIndex DataFrame.
- Add `reddwarf.data_presenter.print_repress()` for printing representative statements.
- Add support for `Loader()` importing data from alternative Polis instances via `polis_instance_url` arg.
- Patch sklearn with a simple `PatchedPipeline`, to allow pipeline steps to access other steps.
- Modify `SparsityAwareScaler` to be able to use captured output from SparsityAware Capture.
- Remove ported Polis PCA functions that are no longer used.
- Remove old `impute_missing_votes()` function that's no longer used.
- In `PolisClusteringResult`, created new `statements_df` and `participants_df` with all raw calculation values.

### Chores

- Moved agora implementation from `reddwarf.agora` to `reddwarf.implementations.agora` (deprecation warning).
- Add missing `conversation.json` fixture file.
- Extract statement processing from polis class-based client to pure util function.
- Add types to fully describe polismath object. ([#28](https://github.com/polis-community/red-dwarf/pull/28))
- Add new fixture for large convo without meta statements. ([#28](https://github.com/polis-community/red-dwarf/pull/28))
- Add ability to filter unit tests and avoid running whole suite. ([#44](https://github.com/polis-community/red-dwarf/pull/44))
- Improve test fixture to download remote Polis data.
- Add helper to support simple sign-flips in Polis test data.
- Remove usage of PolisClient in tests, in favour of [data] Loader.
- Start storing `keep_participant_ids` in fixtures.
- Add solid unit test for expected variance, which is stablest measure we can derive.
- Use dataclasses for `polis_convo_data` test fixture.
- Add `utils.polismath.get_corrected_centroid_guesses()` to initiate centroid guesses from Polis API.
- Remove unused `init_cluster()` helper.

## [0.2.0][] (2025-03-24)

### Fixed

- Relax seaborn version constraint to be compatible with TabPFN. ([#16](https://github.com/polis-community/red-dwarf/issues/16))
- Data loader was not downloading last participant's votes, so most PCA results slightly off. ([#29](https://github.com/polis-community/red-dwarf/issues/29))

### Changes

- Implement `utils.calculate_representativeness()` function. ([#22](https://github.com/polis-community/red-dwarf/issues/22))
- Add color legend for labels in `data_presenter.generate_figure()`. [`d55f535`](https://github.com/polis-community/red-dwarf/pull/24/commits/d55f53588de72620abb984d7c1ac27f8a31d5478) ([#22](https://github.com/polis-community/red-dwarf/issues/22))
- Implement calculations of all comment statistics. ([#25](https://github.com/polis-community/red-dwarf/pull/25))
- Implement `utils.select_representative_statements()` to reproduce polismath output. ([#25](https://github.com/polis-community/red-dwarf/pull/25))
- Migrate from `red-dwarf-democracy` PyPI project namespace to `red-dwarf`.

### Chores

- Restructure `utils.py` into separate files. ([#26](https://github.com/polis-community/red-dwarf/pull/26))
- Add unit tests for `utils.run_pca()` to test against real polismath data.
- Add unit tests for `agora.run_clustering()`.
- Parametrize unit tests for real polis convo data.
- Add testing for notebook examples. ([#34](https://github.com/polis-community/red-dwarf/pull/34))

## [0.1.1][] (2025-03-04)

### Bugfixes

- Fix publishing issue with missing license file. ([#19](https://github.com/polis-community/red-dwarf/issues/19))
  - Workaround for [`pypa/setuptools#4769`](https://github.com/pypa/setuptools/issues/4759).
- Change package name from `reddwarf` to `red-dwarf-democracy`.

## [0.1.0][] (2025-03-04)

- Add Agora/ZKorum to README as sponsor.
- Add low-level stateless functions in `reddwarf.utils`.
  - Add first-pass unit test coverage, and CI.
- Add mid-level stateless `reddwarf.agora` implementation.
  - Add preferred types/modules and function definitions.
- Add code coverage reports for unit tests.
- Document library usage in Jupyter notebooks.
- Create documentation website using `mkdocs`.
- Add `make` targets for common development tasks, and default help target.
- Experimental
  - Add high-level stateful Polis client class implementation.
  - Add high-level stateful data loader class.
    - Support loading from JSON API, CSV export API, local files, and remote directory.
    - Support rate-limiting.
    - Support request caching.
    - Support bypass of Cloudflare for all API endpoints.
  - Add high-level stateful data presenter class.
  - Add integration tests.

<!-- Links -->

[Unreleased]: https://github.com/polis-community/red-dwarf/compare/v0.4.0...main
[0.4.0]: https://github.com/polis-community/red-dwarf/releases/tag/v0.4.0
[0.3.0]: https://github.com/polis-community/red-dwarf/releases/tag/v0.3.0
[0.2.0]: https://github.com/polis-community/red-dwarf/releases/tag/v0.2.0
[0.1.1]: https://github.com/polis-community/red-dwarf/releases/tag/v0.1.1
[0.1.0]: https://github.com/polis-community/red-dwarf/releases/tag/v0.1.0
