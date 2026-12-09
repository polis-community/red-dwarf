from collections.abc import Mapping, Sequence
from typing import Literal, overload

from reddwarf.implementations import base
from reddwarf.types import Id


@overload
def run_pipeline(
    votes: Sequence[Mapping[str, object]],
    reducer: base.ReducerType = "pca",
    reducer_kwargs: dict[str, object] | None = None,
    clusterer: base.ClustererType = "kmeans",
    clusterer_kwargs: dict[str, object] | None = None,
    mod_out_statement_ids: Sequence[Id] | None = None,
    meta_statement_ids: Sequence[Id] | None = None,
    min_user_vote_threshold: int = 7,
    keep_participant_ids: Sequence[Id] | None = None,
    init_centers: list[list[float]] | None = None,
    max_group_count: int = 5,
    force_group_count: int | None = None,
    random_state: int | None = None,
    pick_max: int = 5,
    confidence: float = 0.9,
    consensus_mode: Literal["standard", "legacy"] = "legacy",
    candidate_group_counts: None = None,
    base_clusters: bool = False,
) -> base.TypedPolisClusteringResult: ...


@overload
def run_pipeline(
    votes: Sequence[Mapping[str, object]],
    reducer: base.ReducerType = "pca",
    reducer_kwargs: dict[str, object] | None = None,
    clusterer: base.ClustererType = "kmeans",
    clusterer_kwargs: dict[str, object] | None = None,
    mod_out_statement_ids: Sequence[Id] | None = None,
    meta_statement_ids: Sequence[Id] | None = None,
    min_user_vote_threshold: int = 7,
    keep_participant_ids: Sequence[Id] | None = None,
    init_centers: list[list[float]] | None = None,
    max_group_count: int = 5,
    force_group_count: int | None = None,
    random_state: int | None = None,
    pick_max: int = 5,
    confidence: float = 0.9,
    consensus_mode: Literal["standard", "legacy"] = "legacy",
    *,
    candidate_group_counts: Literal["all"] | list[int],
    base_clusters: bool = False,
) -> base.TypedPolisKMeansCandidatesResult: ...


@overload
def run_pipeline(
    votes: Sequence[Mapping[str, object]],
    reducer: base.ReducerType = "pca",
    reducer_kwargs: dict[str, object] | None = None,
    clusterer: base.ClustererType = "kmeans",
    clusterer_kwargs: dict[str, object] | None = None,
    mod_out_statement_ids: Sequence[Id] | None = None,
    meta_statement_ids: Sequence[Id] | None = None,
    min_user_vote_threshold: int = 7,
    keep_participant_ids: Sequence[Id] | None = None,
    init_centers: list[list[float]] | None = None,
    max_group_count: int = 5,
    force_group_count: int | None = None,
    random_state: int | None = None,
    pick_max: int = 5,
    confidence: float = 0.9,
    consensus_mode: Literal["standard", "legacy"] = "legacy",
    candidate_group_counts: base.CandidateGroupCounts = None,
    base_clusters: bool = False,
) -> base.TypedPolisPipelineResult: ...


def run_pipeline(
    votes: Sequence[Mapping[str, object]],
    reducer: base.ReducerType = "pca",
    reducer_kwargs: dict[str, object] | None = None,
    clusterer: base.ClustererType = "kmeans",
    clusterer_kwargs: dict[str, object] | None = None,
    mod_out_statement_ids: Sequence[Id] | None = None,
    meta_statement_ids: Sequence[Id] | None = None,
    min_user_vote_threshold: int = 7,
    keep_participant_ids: Sequence[Id] | None = None,
    init_centers: list[list[float]] | None = None,
    max_group_count: int = 5,
    force_group_count: int | None = None,
    random_state: int | None = None,
    pick_max: int = 5,
    confidence: float = 0.9,
    consensus_mode: Literal["standard", "legacy"] = "legacy",
    candidate_group_counts: base.CandidateGroupCounts = None,
    base_clusters: bool = False,
) -> base.TypedPolisPipelineResult:
    return base.run_pipeline(
        votes=[dict(vote) for vote in votes],
        reducer=reducer,
        reducer_kwargs=reducer_kwargs or {},
        clusterer=clusterer,
        clusterer_kwargs=clusterer_kwargs or {},
        mod_out_statement_ids=mod_out_statement_ids or [],
        meta_statement_ids=meta_statement_ids or [],
        min_user_vote_threshold=min_user_vote_threshold,
        keep_participant_ids=keep_participant_ids or [],
        init_centers=init_centers,
        max_group_count=max_group_count,
        force_group_count=force_group_count,
        random_state=random_state,
        pick_max=pick_max,
        confidence=confidence,
        consensus_mode=consensus_mode,
        candidate_group_counts=candidate_group_counts,
        base_clusters=base_clusters,
    )


# This is to not break things.
# TODO: Add deprecation warning.
run_clustering = run_pipeline
