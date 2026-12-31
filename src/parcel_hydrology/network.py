"""Prepare a fixed, water-conserving parcel network for repeated scenarios."""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numba import njit
from numpy.typing import ArrayLike

from ._inputs import Floats, Indices, indices, values


@dataclass(frozen=True, slots=True, eq=False)
class FlowPaths:
    """Supply parallel columns for one kind of surface connection.

    Attributes:
        source: Zero-based parcel indices.
        target: Zero-based receiving parcel or reach indices, according to which
            argument of DrainageNetwork receives this table.
        fraction: Positive proportion of source outflow assigned to each path.
        travel_hours: Linear reservoir time constant per path in hours. Zero
            releases the entire volume within the current hour.
    """

    source: ArrayLike
    target: ArrayLike
    fraction: ArrayLike
    travel_hours: ArrayLike


class _Links(NamedTuple):
    """Hold validated surface connections in the caller's order."""

    source: Indices
    target: Indices
    fraction: Floats
    travel_hours: Floats


def _prepare_links(paths: FlowPaths, parcel_count: int, target_count: int) -> _Links:
    """Align and check the columns of one connection table.

    Args:
        paths: Links to downstream parcels or channel reaches.
        parcel_count: Size of the source index space.
        target_count: Size of the destination index space.

    Returns:
        Independent, read-only columns with one value per path.

    Raises:
        ValueError: For invalid indices, dimensions, weights or travel times.
    """
    source = indices(paths.source, "source")
    target = indices(paths.target, "target", size=source.size)
    if (source >= parcel_count).any() or (target >= target_count).any():
        raise ValueError("Flow path index outside the parcel or reach table")
    return _Links(
        source,
        target,
        values(paths.fraction, "fraction", size=source.size, positive=True),
        values(paths.travel_hours, "travel_hours", size=source.size),
    )


@njit(cache=True)
def _all_reach_river(counts: Indices, upstream: Indices, outlets: Indices) -> bool:
    """Walk upstream once from all parcels with a direct path to a river.

    Args:
        counts: Cumulative counts of incoming paths by destination parcel.
        upstream: Sources of those paths sorted by destination.
        outlets: Parcels that send some surface water directly to a river.

    Returns:
        Whether all parcels have a river path. A split that loops back into a
        parcel is allowed if water can still escape that group of parcels.
    """
    seen = np.zeros(counts.size, dtype=np.bool_)
    queue = np.empty(counts.size, dtype=np.int64)
    tail = 0
    for parcel in outlets:
        if not seen[parcel]:
            seen[parcel] = True
            queue[tail] = parcel
            tail += 1
    head = 0
    while head < tail:
        parcel = queue[head]
        head += 1
        start = counts[parcel - 1] if parcel else 0
        for edge in range(start, counts[parcel]):
            source = upstream[edge]
            if not seen[source]:
                seen[source] = True
                queue[tail] = source
                tail += 1
    return tail == counts.size


@dataclass(frozen=True, slots=True, init=False, eq=False)
class DrainageNetwork:
    """Keep parcel areas and flow paths fixed across all land cover scenarios.

    Parcel position identifies a parcel throughout the simulation. The network
    owns its input arrays. Keep those arrays read-only between scenarios.
    """

    area_m2: Floats
    reach_count: int
    drainage_reach: Indices
    to_parcels: _Links
    to_rivers: _Links

    def __init__(
        self,
        *,
        area_m2: ArrayLike,
        reach_count: int,
        drainage_reach: ArrayLike,
        to_parcels: FlowPaths,
        to_rivers: FlowPaths,
    ) -> None:
        """Prepare the network and check conservation before running any weather.

        Args:
            area_m2: Positive area in square metres per parcel.
            reach_count: Number of reaches, including reaches with no local inflow.
            drainage_reach: Reach receiving each parcel's slow soil drainage.
            to_parcels: Surface paths between distinct parcels. Use empty columns
                if all parcels deliver directly to rivers.
            to_rivers: Surface paths from parcels into reaches. Outgoing fractions
                across both tables must sum to one per source within 1e-12.

        Raises:
            ValueError: For invalid areas, indices, connections, closed drainage
                loops, or any parcel with unaccounted flow.
        """
        areas = values(area_m2, "area_m2", positive=True)
        n = areas.size
        if not n or type(reach_count) is not int or reach_count < 1:
            raise ValueError("Supply at least one parcel and one river reach")
        drainage = indices(drainage_reach, "drainage_reach", size=n)
        if (drainage >= reach_count).any():
            raise ValueError("drainage_reach refers to an unknown reach")
        land = _prepare_links(to_parcels, n, n)
        river = _prepare_links(to_rivers, n, reach_count)
        if (land.source == land.target).any():
            raise ValueError("A parcel cannot route to itself")
        total = np.bincount(land.source, land.fraction, minlength=n) + np.bincount(
            river.source, river.fraction, minlength=n
        )
        if not np.allclose(total, 1, atol=1e-12, rtol=0):
            raise ValueError("Surface fractions must sum to one per parcel")
        incoming = np.bincount(land.target, minlength=n).cumsum(dtype=np.int64)
        upstream = land.source[np.argsort(land.target, kind="stable")]
        if not _all_reach_river(incoming, upstream, river.source):
            raise ValueError("Every parcel needs a surface path to a river")
        object.__setattr__(self, "area_m2", areas)
        object.__setattr__(self, "reach_count", reach_count)
        object.__setattr__(self, "drainage_reach", drainage)
        object.__setattr__(self, "to_parcels", land)
        object.__setattr__(self, "to_rivers", river)
