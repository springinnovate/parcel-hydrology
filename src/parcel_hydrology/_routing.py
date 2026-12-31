"""Move surface water between parcels and into channels one hour at a time."""

from typing import NamedTuple

import numpy as np
from numba import njit

from ._inputs import Floats, Indices
from .network import DrainageNetwork, _Links


class _Routes(NamedTuple):
    """Store one scenario's constant path coefficients and mutable water in transit."""

    source: Indices
    target: Indices
    fraction: Floats
    release: Floats
    storage_m3: Floats


def _routes(links: _Links, time_factor: Floats) -> _Routes:
    """Prepare independent linear reservoirs for the paths in one scenario.

    Args:
        links: Paths to parcels or to rivers.
        time_factor: Multipliers for each source parcel's travel time.

    Returns:
        Hourly release fractions and initially empty reservoirs.
    """
    hours = links.travel_hours * time_factor[links.source]
    release = np.ones_like(hours)
    slow = hours > 0
    release[slow] = -np.expm1(-1.0 / hours[slow])
    return _Routes(
        links.source, links.target, links.fraction, release, np.zeros_like(hours)
    )


@njit(cache=True)
def _transfer(paths: _Routes, available: Floats, received: Floats) -> None:
    """Distribute upstream water and release a fraction of each path's new storage.

    Args:
        paths: Surface paths whose reservoir volumes are updated in place.
        available: Source parcel outflows this hour, in cubic metres.
        received: Destination volumes in cubic metres to increment in place.
    """
    for link in range(paths.source.size):
        volume = (
            paths.storage_m3[link]
            + available[paths.source[link]] * paths.fraction[link]
        )
        released = volume * paths.release[link]
        paths.storage_m3[link] = volume - released
        received[paths.target[link]] += released


@njit(cache=True)
def _route_hours(
    land: _Routes,
    streams: _Routes,
    arrivals: Floats,
    runoff: Floats,
    weights: Floats,
    infiltration_limit: Floats,
    space: Floats,
    inflow: Floats,
) -> None:
    """Route a full day without constructing an hours-by-parcels time series.

    Args:
        land: Interparcel reservoirs, updated in place.
        streams: River delivery reservoirs, updated in place.
        arrivals: Incoming water in cubic metres waiting at the hour boundary.
            Updated in place for the following day.
        runoff: Surface water generated locally today in cubic metres per parcel.
        weights: Fractions of the day's local runoff released each hour.
        infiltration_limit: Maximum run-on absorption in cubic metres per hour.
        space: Remaining soil capacity in cubic metres, reduced as water enters.
        inflow: Hour-by-reach volumes in cubic metres to increment in place.
    """
    outgoing = np.empty_like(runoff)
    for hour in range(24):
        for parcel in range(runoff.size):
            absorbed = min(arrivals[parcel], infiltration_limit[parcel], space[parcel])
            space[parcel] -= absorbed
            outgoing[parcel] = runoff[parcel] * weights[hour] + (
                arrivals[parcel] - absorbed
            )
            arrivals[parcel] = 0.0
        # New run-on waits until the next hour, independent of parcel numbering.
        _transfer(land, outgoing, arrivals)
        _transfer(streams, outgoing, inflow[hour])


class SurfaceRouting:
    """Own the surface water still travelling through a single scenario."""

    def __init__(
        self, network: DrainageNetwork, time_factor: Floats, infiltration_m3_h: Floats
    ) -> None:
        """Allocate scenario state once, keeping the topology reusable.

        Args:
            network: Validated drainage geometry.
            time_factor: Travel time multiplier per source parcel.
            infiltration_m3_h: Hourly run-on absorption limit per receiver.
        """
        self._land = _routes(network.to_parcels, time_factor)
        self._streams = _routes(network.to_rivers, time_factor)
        self._arrivals = np.zeros_like(network.area_m2)
        self._infiltration = infiltration_m3_h

    def route_day(
        self, runoff_m3: Floats, weights: Floats, space_m3: Floats, inflow_m3: Floats
    ) -> float:
        """Advance one day and keep the undelivered water for the next day.

        Args:
            runoff_m3: Daily surface runoff per parcel.
            weights: Normalized hourly release profile.
            space_m3: Free soil storage per parcel, decreased in place by run-on.
            inflow_m3: Hourly river volumes to increment in place.

        Returns:
            Total cubic metres still in transit at midnight, including arrivals.
        """
        _route_hours(
            self._land,
            self._streams,
            self._arrivals,
            runoff_m3,
            weights,
            self._infiltration,
            space_m3,
            inflow_m3,
        )
        return float(
            self._land.storage_m3.sum()
            + self._streams.storage_m3.sum()
            + self._arrivals.sum()
        )
