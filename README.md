# Red Dwarf: A Pol.is-like library

&nbsp;&nbsp;
⚫⋆✦⋆⭑⋆⋆⋆⋆⋆
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
[![PyPI - Version](https://img.shields.io/pypi/v/red-dwarf)][pypi]
[![PyPI - Python Version](https://img.shields.io/pypi/pyversions/red-dwarf)][pypi]
[![Run Tests](https://github.com/polis-community/red-dwarf/actions/workflows/test.yml/badge.svg)](https://github.com/polis-community/red-dwarf/actions/workflows/test.yml)
[![Live Polis API Tests](https://github.com/polis-community/red-dwarf/actions/workflows/test-live.yml/badge.svg)](https://github.com/polis-community/red-dwarf/actions/workflows/test-live.yml)
[![Deploy Docs](https://github.com/polis-community/red-dwarf/actions/workflows/deploy-docs.yml/badge.svg)](https://github.com/polis-community/red-dwarf/actions/workflows/deploy-docs.yml)
--------

A <em>DIM</em>ensional <em>RED</em>uction library for reproducing and experimenting with Polis-like data pipelines.

> Red dwarf stars are dim red stars. They are hard to see, but are the most common
> type -- the quiet 70% majority. They burn slow, using fuel efficiently,
> making them the longest-living stars in the universe. They'll be around until
> the last light, even supporting habitable planets for billions of years.
> If there's persistant life out there, it's likely in a long slow dance with a red dwarf.

## Features

- Load Polis conversation data from the API, from CSV exports, or from saved JSON.
- Use one of two pipelines:
  - **Polis-compatible pipeline.** This is the legacy baseline: PCA, KMeans, and heuristic statement selection. Tests compare it with saved Polis API results, within the limits below.
  - **Agora enhanced pipeline.** This pipeline improves statement selection and consensus scoring. It uses [Benjamini-Hochberg][bh-wiki] selection, group-aware consensus from effective agreement, and [Simes'][simes-wiki] p-value combination.
- Use alternative algorithms. We try to give them sensible defaults.
  - Dimensional reduction: [PaCMAP & LocalMAP][pacmap]
    - Planned: [UMAP][umap], [TriMap][trimap], [PHATE][], [ivis][ivis], [LargeVis][largevis]
  - Clustering: [HDBSCAN*][hdbscan]
    - Planned: [EVOC][evoc]
- Make plots with `matplotlib`.
  - Planned: [Plotly][plotly]

## Polis-compatible vs Agora enhanced

- These names are for **Red-Dwarf analysis pipelines**, not the Polis or Agora
  platforms. See the [glossary](GLOSSARY.md).
- The Python imports do not change: `reddwarf.implementations.polis` and
  `reddwarf.implementations.agora`.
- The two pipelines have the same core: PCA and KMeans by default.
- They are different in **statement selection** and **consensus scoring**:
  - The Polis-compatible pipeline keeps the legacy behavior, for comparison.
  - The Agora enhanced pipeline fixes the edge cases below. It does not copy each
    upstream heuristic.

| Feature | Polis-compatible | Agora enhanced |
|---------|-------|-------|
| **Statement selection** | Heuristics and fallbacks. `pick_max=5` by default. | Benjamini-Hochberg selection. No fixed number for each group. |
| **Evidence** | z-score thresholds and a best-agree heuristic | Simes combination of probability and representativeness p-values |
| **Group-aware consensus (agree)** | Legacy default: `prod(pa)` (raw product) | Top-level score: `prod(pa*(1-pd))^(1/n)`. This decreases the score for disagreement. |
| **Output** | Only the selected statements | All candidates, ranked, with `selected` flags. Moderated-out statements are not included. |

In this table:

- `pa` and `pd` are the smoothed agreement and disagreement probabilities for
  each group. `n` is the number of groups.
- The Agora enhanced pipeline calculates its top-level `group_aware_consensus`
  again from the group statistics.
- Its smoothing is different from the standard-mode consensus columns in
  `statements_df`. Do not use these two outputs as equivalents.

### Selection edge cases

- The [Polis-compatible selector tests][polis-selector-tests] record the quirks
  that we kept from Polis.
- The [paired pipeline tests][pipeline-selection-tests] run the two public
  pipelines on the same synthetic votes. They seed two groups, and make sure
  that the group memberships are the same.

| Case | Polis-compatible behavior | Agora enhanced behavior in these tests |
|------|------------------------------|-------------------------------|
| 0 agree / 20 disagree | Can get `best-agree=True`, but with a disagreement label | Selected as disagreement. It shows the agree and disagree counts, and has no best-agree flag. |
| The two groups both agree unanimously | Equal representativeness scores can show best-agree as disagreement | Labeled as agreement |
| A group has only passes, or no votes | A fallback can return a statement that has no agree or disagree votes | Kept as a candidate, with `selected=False`. Not included in the BH hypothesis count for representative selection. |

Also:

- The two pipelines keep strong disagreement that has no agreement headline.
- Some bugs in the Red-Dwarf port dropped these results or gave an incorrect
  `n-agree`. We fixed these bugs in the **Polis-compatible pipeline** too.
- The quirks from Polis stay, for compatibility.
- If you use the rankings from the Agora enhanced pipeline, look at `selected`.
  Do not use each candidate as a recommendation.

Limits:

- These tests show specific improvements. They do not show that the statistics
  are better in all conditions, or that the end-to-end FDR is calibrated.
- The Simes and BH guarantees are true only when their assumptions are true.
- Simes combines evidence. It does not require both a majority and a difference
  between groups.
- See also the [ranker and consensus unit tests][agora-stats-tests].

### How Polis compatibility is tested

- **Small conversations.** The [parity test][polis-parity-tests] calculates the
  results again from saved votes and statement metadata. Then it compares them
  with raw Polis `/api/v3/math/pca2` responses, saved as `math-pca2.json`.
  - The two [fixtures][polis-fixtures] have 23 and 27 participants.
  - It checks PCA, projections, group memberships, extremity, priorities,
    representative statements, consensus, and group-aware consensus.
  - Where necessary, it uses numerical tolerances.
  - This is a **controlled comparison**. We align the PCA signs. The group count
    and the initial centers come from the API. We supply the IDs of the
    participants to keep.
  - Thus, it does not show that the group count or history is the same as Polis
    without help. It does not run the Clojure implementation.
- **Larger conversations.** The [real-data tests][real-data-tests] use
  8 real Polis conversations, of 174 to 1,583 participants. They are not part of
  the default test run.
  - They check our projections against Polis' saved base-cluster centers.
  - They run Polis' Clojure clustering on our projections, and check that base
    clustering gives the same result.
- **Data loading.** The [live-loader tests][loader-tests] check data download and
  data compatibility. They do not check the full pipeline against live
  conversations.

### Base clusters

- **Polis.** By default, Polis first puts participant projections into a maximum
  of 100 **base clusters**. Then it finds opinion groups from the weighted
  centers of these base clusters.
  - This is an approximation for scale. Its purpose is not only to draw fewer
    dots.
- **Red-Dwarf, by default.** Red-Dwarf finds opinion groups directly from
  participant projections.
  - The analysis does not need base clusters.
  - When participants stay separate, the group search keeps more detail.
- **Red-Dwarf, with base clusters.** The Polis-compatible pipeline can use
  Polis-style base clustering. To use it, set
  `run_clustering(..., base_clusters=True)`.
  - From a cold start, it gives the same result as Polis' Clojure clustering on
    the same projections.
  - Polis also keeps clustering state from previous runs. Red-Dwarf does not.
    Thus, above 100 participants, the results can be a little different from the
    results that Polis shows.
  - The Agora enhanced pipeline does not support base clustering.
- **Export for Polis-compatible frontends.** Use
  `reddwarf.utils.polismath.to_polis_base_cluster_keys()`.
  - It exports the `base-clusters`, `group-clusters`, `votes-base` and
    `bidToPid` keys from a Polis-compatible result.
  - It works with or without base clustering. Without base clustering, each
    participant is a base cluster.

Agora enhanced roadmap: simpler input and output APIs, better default algorithms, less DataFrame complexity, and more outputs.

## Goals

Code that aspires to embody and support democratic values should be...

- **Legible.** It should be explorable and auditable not just to researchers, but to as many curious citizens as possible.
- **Re-usable.** It should be easily used in contexts in which its original creators did not anticipate, nor perhaps even desire.
- **Collectively stewarded.** It should grow and govern itself democratically and in a plural fashion.

## Roadmap

For now, see [this related issue](https://github.com/patcon/red-dwarf/issues/4)

## Sponsors

<p>
  <a href="https://www.agoracitizen.network" rel="noopener sponsored" target="_blank">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/agora-logo-white.png" />
      <img width="128" height="67" src="docs/agora-logo-gradient.png" alt="Agora Citizen Network" title="Where citizens converge to exchange and debate ideas" loading="lazy" />
    </picture>
  </a>
</p>

Red Dwarf is generously sponsored by [ZKorum SAS](https://zkorum.com), creators of the [Agora Citizen Network](https://www.agoracitizen.network).

Are you or your organization eager to see more platforms and community built around democracy-supporting algorithms like these? **Please consider [getting in touch on Discord](#get-involved) and supporting our continued work!** (ping @patcon)

## Usage

```
# OFFICIAL RELEASES

# For core, the Polis-compatible pipeline: PCA + K-means
# (~60MB beyond scikit-learn disk space)
pip install red-dwarf

# For additional algorithms beyond classic polis: PaCMAP, LocalMAP, HDBSCAN, etc.
pip install red-dwarf[alt-algos]

# For additional packages for visualizing plots
pip install red-dwarf[plots]

# For everything (~60MB beyond core packages)
pip install red-dwarf[all]
# pip install red-dwarf[alt-algos,plots]
```

To start, we recommend the Agora enhanced pipeline. See [`docs/notebooks/agora-demo.ipynb`][agora-notebook].

For the Polis-compatible baseline, see [`docs/notebooks/polis-implementation-demo.ipynb`][polis-notebook]. Also see the [testing limits above](#how-polis-compatibility-is-tested).

| screenshot of library-generated notebook | screenshot of Polis-generated report |
|---|---|
| [![screen of the sample jupyter notebook](docs/notebook-screenshot.png)][polis-notebook] | ![screenshot of the polis report](https://imgur.com/blkIEtW.png) |

- [`docs/notebooks/agora-demo.ipynb`](https://github.com/polis-community/red-dwarf/blob/main/docs/notebooks/agora-demo.ipynb) — Agora enhanced pipeline quickstart _(recommended)_
- [`docs/notebooks/polis-implementation-demo.ipynb`](https://github.com/polis-community/red-dwarf/blob/main/docs/notebooks/polis-implementation-demo.ipynb) — Polis-compatible pipeline baseline
- [`docs/notebooks/loading-data.ipynb`](https://github.com/polis-community/red-dwarf/blob/main/docs/notebooks/loading-data.ipynb)
- [`docs/notebooks/heatmap.ipynb`](https://github.com/polis-community/red-dwarf/blob/main/docs/notebooks/heatmap.ipynb)
- [`docs/notebooks/dump-downloaded-polis-data.ipynb`](https://github.com/polis-community/red-dwarf/blob/main/docs/notebooks/dump-downloaded-polis-data.ipynb)
- Advanced
   - [`docs/notebooks/map-xids.ipynb`](https://github.com/polis-community/red-dwarf/blob/main/docs/notebooks/map-xids.ipynb)
   - [`docs/notebooks/alternative-algorithms.ipynb`](https://github.com/polis-community/red-dwarf/blob/main/docs/notebooks/alternative-algorithms.ipynb)
   - [`docs/notebooks/strip-pass-votes.ipynb`](https://github.com/polis-community/red-dwarf/blob/main/docs/notebooks/strip-pass-votes.ipynb)
   - [`docs/notebooks/untested/tabpfn-experiment.ipynb`](https://github.com/polis-community/red-dwarf/blob/main/docs/notebooks/untested/tabpfn-experiment.ipynb)

## Architecture

This diagram shows the general pipeline of Polis-like processes. We want Red-Dwarf to support all of it. For more information, see [issue #53](https://github.com/polis-community/red-dwarf/issues/53#issuecomment-2942923628).

![](https://github.com/user-attachments/assets/8b7b5bfc-7127-4a27-8316-7528209d7c8e)

## Get Involved

### Running it for local development

1. Install Python. We recommend a virtual environment.
2. Install uv, the Python package manager. For example: `pip install uv`.
3. Install the dependencies: `make install-dev`.
4. Run `make` to see the other make commands.

You can also run one of the `.ipynb` notebooks. To use the local source, change the install command at the top of the notebook to `%pip install -e ../../`.

### Contributing

- [Join][pug-discord] the _Polis User Group (PUG)_ **Discord** server.
- Open a **GitHub issue**.
- Submit a **GitHub pull request**.
- Read the [**_Awesome Polis_ directory**][awesome-polis]. It lists related projects, academic papers, and other resources.
   - To find other people and groups in this field, use the _"People"_ section.


## Changelog

See [`CHANGELOG.md`][changelog].

## License

[MPL 2.0: Mozilla Public License 2.0][mplv2] (See [`LICENSE`][license])

<!-- Links -->
   [pypi]: https://pypi.org/project/red-dwarf/
   [stellarpunk]: https://www.youtube.com/watch?v=opnkQVZrhAw

   [bh-wiki]: https://en.wikipedia.org/wiki/False_discovery_rate#Benjamini%E2%80%93Hochberg_procedure
   [simes-wiki]: https://en.wikipedia.org/wiki/Simes%27_test
   [polis-selector-tests]: https://github.com/polis-community/red-dwarf/blob/main/tests/utils/test_representative_statements.py
   [pipeline-selection-tests]: https://github.com/polis-community/red-dwarf/blob/main/tests/implementations/test_pipeline_representative_selection.py
   [agora-stats-tests]: https://github.com/polis-community/red-dwarf/blob/main/tests/utils/test_agora_stats.py
   [polis-parity-tests]: https://github.com/polis-community/red-dwarf/blob/main/tests/implementations/test_polis.py
   [polis-fixtures]: https://github.com/polis-community/red-dwarf/blob/main/tests/conftest.py
   [loader-tests]: https://github.com/polis-community/red-dwarf/blob/main/tests/test_data_loader.py
   [real-data-tests]: https://github.com/polis-community/red-dwarf/blob/main/tests/real_data/README.md

   [pacmap]: https://github.com/YingfanWang/PaCMAP
   [umap]: https://github.com/lmcinnes/umap
   [trimap]: https://github.com/eamid/trimap
   [phate]: https://github.com/KrishnaswamyLab/PHATE
   [ivis]: https://github.com/beringresearch/ivis
   [largevis]: https://github.com/lferry007/LargeVis

   [hdbscan]: https://github.com/scikit-learn-contrib/hdbscan
   [evoc]: https://github.com/TutteInstitute/evoc

   [plotly]: https://plotly.com/python/

   [agora-notebook]: https://github.com/polis-community/red-dwarf/blob/main/docs/notebooks/agora-demo.ipynb
   [polis-notebook]: https://github.com/polis-community/red-dwarf/blob/main/docs/notebooks/polis-implementation-demo.ipynb
   [notebooks]: https://github.com/polis-community/red-dwarf/tree/main/docs/notebooks/
   [ZKorum]: https://github.com/zkorum
   [agora]: https://www.agoracitizen.network/
   [ngi-funding]: https://trustchain.ngi.eu/zkorum/
   [MPLv2]: https://choosealicense.com/licenses/mpl-2.0/
   [license]: https://github.com/polis-community/red-dwarf/blob/main/LICENSE
   [pug-discord]: https://discord.com/invite/wFWB8kzQpP
   [awesome-polis]: http://patcon.github.io/awesome-polis/
   [changelog]: CHANGELOG.md
