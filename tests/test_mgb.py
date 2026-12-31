"""Exercise MGB input admission and the live Fortran interface."""

import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from parcel_hydrology import (
    DrainageNetwork,
    FlowPaths,
    LandCover,
    RiverReach,
    WeatherDay,
    route_mgb,
    simulate,
)

OUTLET = RiverReach(
    downstream=None,
    area_km2=10,
    length_km=10,
    width_m=30,
    slope=0.0001,
    manning_n=0.04,
    bank_elevation_m=10,
    bankfull_depth_m=2,
    floodplain=((11, 1), (12, 1.5)),
    initial_flow_m3_s=0,
)


@pytest.fixture
def driver() -> Path:
    """Find the built MGB executable for tests that require live hydraulics.

    Returns:
        Path from PARCEL_MGB or the default local build directory.

    Raises:
        FileNotFoundError: If an explicitly selected driver does not exist.
    """
    if "PARCEL_MGB" in os.environ:
        return Path(os.environ["PARCEL_MGB"]).resolve(strict=True)
    path = Path("build/parcel-mgb")
    if not path.is_file():
        pytest.skip("Build native/parcel_mgb.f90 or set PARCEL_MGB")
    return path


def test_inflow_units_and_channel_storage(driver: Path) -> None:
    """A single hydraulic step must close the below-bank channel balance.

    Args:
        driver: Locally compiled MGB driver.
    """
    # At MGB's initial 0.00001 m depth, its CFL step exceeds the full first hour.
    result = route_mgb([OUTLET], [[[60_000]]], executable=driver, outlet_slope=0.0001)
    assert result.discharge_m3_s.shape == (1, 1)
    released = result.discharge_m3_s[0, 0] * 3600
    assert released > 0
    added = (result.water_level_m[0, 0] - 8 - 0.00001) * 30 * 10_000
    assert added + released == pytest.approx(60_000, abs=1e-5)
    assert result.water_area_km2[0, 0] == pytest.approx(0.3)


def test_parcel_storm_propagates_to_outlet_across_days(driver: Path) -> None:
    """A pulse in the final hour should raise the downstream reach the next day.

    Args:
        driver: Locally compiled MGB driver.
    """
    network = DrainageNetwork(
        area_m2=[1e6],
        reach_count=2,
        drainage_reach=[0],
        to_parcels=FlowPaths([], [], [], []),
        to_rivers=FlowPaths([0], [0], 1, 0),
    )
    cover = LandCover(
        soil_capacity_mm=10,
        runoff_shape=0,
        drainage_mm_day=0,
        et_coefficient=1,
        runon_mm_h=0,
    )
    storm = WeatherDay(rain_mm=110, reference_et_mm=0, runoff_profile=[0] * 23 + [1])
    days = simulate(
        network, [cover], [0], [storm, replace(storm, rain_mm=0)], initial_soil_mm=0
    )
    tributary = replace(
        OUTLET, downstream=1, bank_elevation_m=11, floodplain=((12, 1), (13, 1.5))
    )
    channels = [tributary, OUTLET]
    wet = route_mgb(
        channels,
        (d.hourly_inflow_m3 for d in days),
        executable=driver,
        outlet_slope=0.0001,
    )
    dry = route_mgb(
        channels, [np.zeros((48, 2))], executable=driver, outlet_slope=0.0001
    )
    assert wet.water_level_m.shape == (48, 2)
    np.testing.assert_array_equal(wet.water_level_m[:23], dry.water_level_m[:23])
    assert wet.water_level_m[23, 0] > dry.water_level_m[23, 0] + 0.3
    assert wet.discharge_m3_s[24:, 1].max() > dry.discharge_m3_s[24:, 1].max() + 0.1


def test_floodplain_expands_above_bankfull(driver: Path) -> None:
    """A large first-hour pulse must increase the area beyond the channel.

    Args:
        driver: Locally compiled MGB driver.
    """
    flooded = route_mgb([OUTLET], [[[850_000]]], executable=driver, outlet_slope=0.0001)
    assert flooded.water_level_m[0, 0] == pytest.approx(10.5, abs=1e-4)
    assert flooded.water_area_km2[0, 0] == pytest.approx(0.65, abs=1e-4)


@pytest.mark.parametrize(
    ("reach", "error"),
    [
        (replace(OUTLET, downstream=0), "cycle"),
        (replace(OUTLET, downstream=1), "unknown downstream"),
        (replace(OUTLET, width_m=0), "positive"),
        (replace(OUTLET, floodplain=((10, 2),)), "increase"),
        (replace(OUTLET, floodplain=((11, 2), (12, 1))), "nondecreasing"),
        (replace(OUTLET, floodplain=()), "levels"),
    ],
)
def test_invalid_geometry_precedes_driver(reach: RiverReach, error: str) -> None:
    """Reject invalid geometry before launching a native process.

    Args:
        reach: Invalid isolated reach.
        error: Expected explanation.
    """
    with pytest.raises(ValueError, match=error):
        route_mgb([reach], [[[1]]], executable=Path("unused"), outlet_slope=0.001)


@pytest.mark.parametrize("block", [[], [[1, 2]], [[float("nan")]], [[-1]]])
def test_invalid_inflows(block: list[list[float]]) -> None:
    """Reject incomplete or invalid lateral inflow records.

    Args:
        block: One invalid block of hourly reach volumes.
    """
    with pytest.raises(ValueError, match="inflow"):
        route_mgb([OUTLET], [block], executable=Path("unused"), outlet_slope=0.001)
