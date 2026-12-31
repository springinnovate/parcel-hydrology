"""Time one synthetic year of parcel and river calculations after compilation."""

import os
from collections.abc import Iterator
from pathlib import Path
from time import perf_counter

import numpy as np
from numpy.typing import NDArray

from parcel_hydrology import (
    DrainageNetwork,
    FlowPaths,
    LandCover,
    RiverReach,
    WeatherDay,
    route_mgb,
    simulate,
)


def make_network(parcels: int, reaches: int) -> DrainageNetwork:
    """Create a reproducible workload with four or five parcel paths per source.

    Args:
        parcels: Number of rectangular 20 ha parcels in the test.
        reaches: Number of river columns for the outlet assignments.

    Returns:
        A synthetic multi-flow network with the balance draining to a river.
    """
    ids = np.arange(parcels)
    reach = ids * reaches // parcels
    degree = 4 + ids % 2
    source = np.repeat(ids, degree)
    offsets = np.arange(source.size) - np.repeat(np.cumsum(degree) - degree, degree) + 1
    keep = source + offsets < parcels
    source, offsets = source[keep], offsets[keep]
    fraction = 0.8 / degree[source]
    direct = 1 - np.bincount(source, fraction, minlength=parcels)
    return DrainageNetwork(
        area_m2=np.full(parcels, 200_000.0),
        reach_count=reaches,
        drainage_reach=reach,
        to_parcels=FlowPaths(source, source + offsets, fraction, 0.35 * offsets),
        to_rivers=FlowPaths(ids, reach, direct, 1.5),
    )


def make_rivers(count: int) -> list[RiverReach]:
    """Build ten-reach river chains with a metre of fall per segment.

    Args:
        count: Number of 10 km reaches, a multiple of ten.

    Returns:
        Synthetic hydraulic parameters in reach index order.
    """
    channels = []
    for index in range(count):
        bank = 110 - index % 10
        channels.append(
            RiverReach(
                downstream=None if index % 10 == 9 else index + 1,
                area_km2=110,
                length_km=10,
                width_m=70,
                slope=0.0001,
                manning_n=0.035,
                bank_elevation_m=bank,
                bankfull_depth_m=3,
                floodplain=((bank + 1, 5), (bank + 3, 15), (bank + 8, 40)),
                initial_flow_m3_s=5,
            )
        )
    return channels


def inflows(network: DrainageNetwork, days: int) -> Iterator[NDArray[np.float64]]:
    """Alternate two covers and produce a uniform 40 mm storm every third day.

    Args:
        network: Fixed synthetic test network.
        days: Number of consecutive daily land calculations.

    Yields:
        Hourly reach volumes, one block per day.
    """
    pasture = LandCover(
        soil_capacity_mm=60,
        runoff_shape=0.25,
        drainage_mm_day=1,
        et_coefficient=0.9,
        runon_mm_h=1,
    )
    forest = LandCover(
        soil_capacity_mm=175,
        runoff_shape=0.2,
        drainage_mm_day=2,
        et_coefficient=1.12,
        runon_mm_h=10,
        travel_factor=1.4,
    )
    storm = WeatherDay(
        rain_mm=40, reference_et_mm=3, runoff_profile=[0] * 9 + [1 / 6] * 6 + [0] * 9
    )
    dry = WeatherDay(rain_mm=0, reference_et_mm=3, runoff_profile=[1 / 24] * 24)
    weather = (storm if day % 3 == 0 else dry for day in range(days))
    land = np.arange(network.area_m2.size) % 2
    for result in simulate(
        network, [pasture, forest], land, weather, initial_soil_mm=40
    ):
        yield result.hourly_inflow_m3


def main() -> None:
    """Run a year with 500,000 parcels and 910 river reaches using a local MGB build.

    Raises:
        OSError: If the native driver is unavailable or cannot write its results.
    """
    executable = Path(os.environ.get("PARCEL_MGB", "build/parcel-mgb"))
    # Compile the numerical kernels outside the measured run.
    list(inflows(make_network(80, 10), 2))
    start = perf_counter()
    network = make_network(500_000, 910)
    reaches = make_rivers(network.reach_count)
    prepared = perf_counter()
    print(f"Network preparation  {prepared-start:.2f} s", flush=True)
    print(
        f"Surface paths  {network.to_parcels.source.size+network.to_rivers.source.size:,}",
        flush=True,
    )
    river = route_mgb(
        reaches, inflows(network, 365), executable=executable, outlet_slope=0.0001
    )
    print(f"Simulation including file transfers  {perf_counter()-prepared:.2f} s")
    print(f"Hourly records  {river.discharge_m3_s.shape}")
    print(f"Maximum outlet discharge  {river.discharge_m3_s[:,9::10].max():.3f} m³/s")


if __name__ == "__main__":
    main()
