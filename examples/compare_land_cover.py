"""Compare the same 100 ha conversion uphill and beside a river on a fixed network."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from parcel_hydrology import (
    DrainageNetwork,
    FlowPaths,
    LandCover,
    RiverReach,
    WeatherDay,
    route_mgb,
    simulate,
)


def compare(executable: Path | None) -> None:
    """Print results for three scenarios using identical weather and soil water.

    Args:
        executable: Optional path to a locally compiled parcel-mgb driver. Without
            it, report only water delivered to the channels.

    Raises:
        OSError: If the requested river executable cannot be run.
    """
    # Parcel 0 drains across parcel 1. Parcel 2 enters the downstream reach directly.
    network = DrainageNetwork(
        area_m2=[1_000_000] * 3,
        reach_count=2,
        drainage_reach=[0, 0, 1],
        to_parcels=FlowPaths(source=[0], target=[1], fraction=[1], travel_hours=[2]),
        to_rivers=FlowPaths(
            source=[1, 2], target=[0, 1], fraction=[1, 1], travel_hours=[1, 3]
        ),
    )
    pasture = LandCover(
        soil_capacity_mm=50,
        runoff_shape=0.25,
        drainage_mm_day=0.8,
        et_coefficient=0.85,
        runon_mm_h=1,
    )
    forest = LandCover(
        soil_capacity_mm=180,
        runoff_shape=0.15,
        drainage_mm_day=1.5,
        et_coefficient=1.2,
        runon_mm_h=6,
        travel_factor=1.5,
    )
    reaches = [
        RiverReach(
            downstream=1,
            area_km2=2,
            length_km=10,
            width_m=10,
            slope=0.0001,
            manning_n=0.04,
            bank_elevation_m=101,
            bankfull_depth_m=1,
            floodplain=((102, 0.5), (103, 1.0)),
            initial_flow_m3_s=0.1,
        ),
        RiverReach(
            downstream=None,
            area_km2=1,
            length_km=10,
            width_m=15,
            slope=0.0001,
            manning_n=0.04,
            bank_elevation_m=100,
            bankfull_depth_m=1,
            floodplain=((101, 0.6), (102, 1.0)),
            initial_flow_m3_s=0.2,
        ),
    ]
    dry = WeatherDay(rain_mm=0, reference_et_mm=3, runoff_profile=[1 / 24] * 24)
    storm = WeatherDay(
        rain_mm=75, reference_et_mm=3, runoff_profile=[0] * 9 + [1 / 6] * 6 + [0] * 9
    )
    weather = [dry, storm] + [dry] * 12
    scenarios = {
        "All pasture": [0, 0, 0],
        "Forest uphill": [1, 0, 0],
        "Forest by river": [0, 1, 0],
    }
    print("Synthetic 14-day experiment with a 75 mm storm")
    print(
        "Scenario           Delivered (m³)   Change (m³)"
        + ("   Peak outlet (m³/s)   Peak level (m)" if executable else "")
    )
    baseline = None
    for name, assignment in scenarios.items():
        results = simulate(
            network, [pasture, forest], assignment, weather, initial_soil_mm=30
        )
        blocks = [result.hourly_inflow_m3 for result in results]
        delivered = float(np.sum(blocks))
        if baseline is None:
            baseline = delivered
        line = f"{name:<18}{delivered:14,.1f}{delivered-baseline:+15,.1f}"
        if executable:
            river = route_mgb(
                reaches, blocks, executable=executable, outlet_slope=0.0001
            )
            line += f"{river.discharge_m3_s[:,1].max():21.3f}{river.water_level_m[:,1].max():17.3f}"
        print(line)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mgb", type=Path, help="Path to the compiled parcel-mgb executable"
    )
    compare(parser.parse_args().mgb)
