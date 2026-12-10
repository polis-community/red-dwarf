import warnings
from typing import TYPE_CHECKING, Literal, TypeAlias, Union

from numpy.typing import NDArray

from reddwarf.exceptions import try_import
from reddwarf.sklearn.base_clusters import PolisBaseClusteredKMeans
from reddwarf.sklearn.cluster import PolisKMeans
from reddwarf.utils.clusterer.kmeans import find_best_kmeans

if TYPE_CHECKING:
    from hdbscan import HDBSCAN

    from reddwarf.sklearn.base_clusters import PolisBaseClusteredKMeans
    from reddwarf.sklearn.cluster import PolisKMeans

ClustererModel: TypeAlias = Union["HDBSCAN", "PolisKMeans", "PolisBaseClusteredKMeans"]
ClustererType: TypeAlias = Literal["hdbscan", "kmeans"]


def run_clusterer(
    X_participants_clusterable: NDArray,
    clusterer: ClustererType = "kmeans",
    force_group_count=None,
    max_group_count=5,
    init_centers=None,
    random_state=None,
    base_clusters: bool = False,
    **clusterer_kwargs,
) -> ClustererModel | None:
    if base_clusters and clusterer != "kmeans":
        raise ValueError("base_clusters is only supported with the kmeans clusterer")

    match clusterer:
        case "kmeans":
            if clusterer_kwargs:
                # TODO: Support passing in arbitrary clusterer_kwargs.
                warnings.warn(
                    "clusterer_kwargs are ignored for the kmeans clusterer: "
                    f"{sorted(clusterer_kwargs)}",
                    UserWarning,
                    stacklevel=2,
                )
            if force_group_count:
                k_bounds = [force_group_count, force_group_count]
            else:
                k_bounds = [2, max_group_count]

            if base_clusters:
                return PolisBaseClusteredKMeans(
                    n_base_clusters=100,
                    k_bounds=k_bounds,
                    # Force polis strategy of initiating cluster centers. See: PolisKMeans.
                    init="polis",
                    init_centers=init_centers,
                    random_state=random_state,
                ).fit(X_participants_clusterable)

            _, _, kmeans = find_best_kmeans(
                X_to_cluster=X_participants_clusterable,
                k_bounds=k_bounds,
                # Force polis strategy of initiating cluster centers. See: PolisKMeans.
                init="polis",
                init_centers=init_centers,
                random_state=random_state,
            )

            return kmeans

        case "hdbscan":
            hdbscan = try_import("hdbscan", extra="alt-algos")

            hdb = hdbscan.HDBSCAN(**clusterer_kwargs)
            hdb.fit(X_participants_clusterable)

            return hdb
        case _:
            raise NotImplementedError("clusterer type unknown")
