"""Check measured water volumes and timing on small networks with known solutions."""

from dataclasses import replace
from math import exp

import numpy as np
import pytest

from parcel_hydrology import DrainageNetwork, FlowPaths, LandCover, WeatherDay, simulate

BUCKET = LandCover(
    soil_capacity_mm=10,
    runoff_shape=0,
    et_coefficient=1,
    drainage_mm_day=0,
    runon_mm_h=0,
)
PULSE = WeatherDay(rain_mm=20, reference_et_mm=0, runoff_profile=[1] + [0] * 23)
EMPTY = FlowPaths([], [], [], [])


def single_parcel(hours: float = 0.0) -> DrainageNetwork:
    """Prepare a parcel where one millimetre equals one cubic metre.

    Args:
        hours: Time constant of its path to the reach.

    Returns:
        A network with one parcel discharging into one river.
    """
    return DrainageNetwork(
        area_m2=[1000],
        reach_count=1,
        drainage_reach=[0],
        to_parcels=EMPTY,
        to_rivers=FlowPaths([0], [0], [1], [hours]),
    )


def test_split_flow_and_midnight_carryover() -> None:
    """Deliver a known storm fraction directly and split the rest between neighbours."""
    network = DrainageNetwork(
        area_m2=[1000, 2000, 500],
        reach_count=2,
        drainage_reach=[0, 0, 1],
        to_parcels=FlowPaths([0, 0], [1, 2], [0.25, 0.5], 0),
        to_rivers=FlowPaths([0, 1, 2], [0, 0, 1], [0.25, 1, 1], 0),
    )
    late = replace(PULSE, rain_mm=[30, 0, 0], runoff_profile=[0] * 23 + [1])
    storm, dry = simulate(
        network,
        [BUCKET],
        [0, 0, 0],
        [late, replace(PULSE, rain_mm=0)],
        initial_soil_mm=0,
    )
    assert storm.runoff_m3 == 20
    assert storm.in_transit_m3 == 15
    np.testing.assert_array_equal(storm.hourly_inflow_m3[-1], [5, 0])
    assert not storm.hourly_inflow_m3[:-1].any()
    np.testing.assert_array_equal(dry.hourly_inflow_m3[0], [5, 10])
    assert not dry.hourly_inflow_m3[1:].any()
    assert dry.in_transit_m3 == dry.balance_error_m3 == storm.balance_error_m3 == 0


def test_placement_changes_delivery_and_leaves_baseline_reusable() -> None:
    """Only the downslope forest can absorb surface water from adjacent pasture."""
    network = DrainageNetwork(
        area_m2=[1e6, 1e6],
        reach_count=1,
        drainage_reach=[0, 0],
        to_parcels=FlowPaths([0], [1], 1, 0),
        to_rivers=FlowPaths([1], [0], 1, 0),
    )
    forest = replace(BUCKET, soil_capacity_mm=30, runon_mm_h=8)
    baseline, hill, bank, rerun = [
        next(simulate(network, [BUCKET, forest], cover, [PULSE], initial_soil_mm=0))
        for cover in ([0, 0], [1, 0], [0, 1], [0, 0])
    ]
    assert baseline.hourly_inflow_m3.sum() == 20_000
    assert hill.runoff_m3 == bank.runoff_m3 == 10_000
    assert hill.hourly_inflow_m3.sum() == 10_000
    assert bank.hourly_inflow_m3.sum() == 2_000
    assert bank.reinfiltration_m3 == 8_000
    assert bank.soil_storage_m3 == 38_000
    np.testing.assert_array_equal(baseline.hourly_inflow_m3, rerun.hourly_inflow_m3)


def test_receiver_area_and_storage_limit() -> None:
    """One millimetre of free soil in a two-hectare receiver stores exactly 20 m³."""
    graph = DrainageNetwork(
        area_m2=[10000, 20000],
        reach_count=1,
        drainage_reach=[0, 0],
        to_parcels=FlowPaths([0], [1], 1, 0),
        to_rivers=FlowPaths([1], [0], 1, 0),
    )
    result = next(
        simulate(
            graph,
            [replace(BUCKET, runon_mm_h=5)],
            [0, 0],
            [replace(PULSE, rain_mm=[20, 0])],
            initial_soil_mm=[0, 9],
        )
    )
    assert result.reinfiltration_m3 == 20
    assert result.hourly_inflow_m3[1, 0] == 80


def test_reservoir_recession_and_cover_time_factor() -> None:
    """A time constant of 24 hours retains exp(-1) of an initial pulse at midnight."""
    water = simulate(
        single_parcel(12),
        [replace(BUCKET, travel_factor=2)],
        [0],
        [PULSE, replace(PULSE, rain_mm=0)],
        initial_soil_mm=0,
    )
    first, second = water
    assert first.in_transit_m3 == pytest.approx(10 * exp(-1))
    assert second.in_transit_m3 == pytest.approx(10 * exp(-2))
    expected = 10 * np.exp(-np.arange(48) / 24) * (1 - exp(-1 / 24))
    np.testing.assert_allclose(
        np.concatenate([first.hourly_inflow_m3, second.hourly_inflow_m3])[:, 0],
        expected,
    )


def test_partial_saturation_and_two_dry_days() -> None:
    """Check ARNO generation, slow flow, actual evaporation and a dry soil limit."""
    soil = replace(BUCKET, runoff_shape=1, soil_capacity_mm=100, drainage_mm_day=10)
    rain = replace(PULSE, rain_mm=50)
    dry = replace(PULSE, rain_mm=0, reference_et_mm=100)
    wet, drying, empty = simulate(
        single_parcel(), [soil], [0], [rain, dry, dry], initial_soil_mm=0
    )
    # 50 - 100 + 100 * (1 - 50/200)^2 = 6.25 mm of direct runoff.
    assert wet.runoff_m3 == pytest.approx(6.25)
    assert wet.soil_storage_m3 == pytest.approx(43.75)
    assert drying.drainage_m3 == pytest.approx(4.375)
    np.testing.assert_allclose(drying.hourly_inflow_m3, 4.375 / 24)
    assert drying.evapotranspiration_m3 == pytest.approx(39.375)
    assert (
        empty.soil_storage_m3 == empty.evapotranspiration_m3 == empty.drainage_m3 == 0
    )


def test_escaping_cycle_and_independent_input_arrays() -> None:
    """Allow a split that drains a loop, and preserve the prepared flow fractions."""
    weights = np.array([1.0, 0.5])
    graph = DrainageNetwork(
        area_m2=[1000, 1000],
        reach_count=1,
        drainage_reach=[0, 0],
        to_parcels=FlowPaths([0, 1], [1, 0], weights, 0),
        to_rivers=FlowPaths([1], [0], 0.5, 0),
    )
    weights[:] = 0
    result = next(
        simulate(
            graph,
            [BUCKET],
            [0, 0],
            [replace(PULSE, rain_mm=[20, 0])],
            initial_soil_mm=0,
        )
    )
    assert result.in_transit_m3 == pytest.approx(10 / 2**12)
    assert result.hourly_inflow_m3.sum() == pytest.approx(10 - 10 / 2**12)


@pytest.mark.parametrize(
    ("land", "rivers", "error"),
    [
        (EMPTY, FlowPaths([0, 1], [0, 0], [1, 0.99], 0), "sum to one"),
        (EMPTY, FlowPaths([0, 1], [0, 0], [1, 1], -1), "travel_hours"),
        (EMPTY, FlowPaths([0, 1], [0, 1], 1, 0), "outside"),
        (EMPTY, FlowPaths([0.1, 1], [0, 0], 1, 0), "integer"),
        (FlowPaths([0, 1], [1, 0], 1, 0), EMPTY, "path to a river"),
        (FlowPaths([0], [0], 1, 0), FlowPaths([1], [0], 1, 0), "itself"),
    ],
)
def test_invalid_network(land: FlowPaths, rivers: FlowPaths, error: str) -> None:
    """Reject malformed flow connections during network preparation.

    Args:
        land: Parcel connections.
        rivers: Direct river connections.
        error: Expected explanation.
    """
    with pytest.raises(ValueError, match=error):
        DrainageNetwork(
            area_m2=[1000, 1000],
            reach_count=1,
            drainage_reach=[0, 0],
            to_parcels=land,
            to_rivers=rivers,
        )


@pytest.mark.parametrize(
    ("day", "error"),
    [
        (replace(PULSE, rain_mm=-1), "rain_mm"),
        (replace(PULSE, reference_et_mm=np.nan), "reference_et_mm"),
        (replace(PULSE, rain_mm=[10, 12]), "length"),
        (replace(PULSE, runoff_profile=[1] * 24), "sum"),
        (replace(PULSE, runoff_profile=[1] * 23), "length"),
    ],
)
def test_invalid_weather(day: WeatherDay, error: str) -> None:
    """Check each day's inputs when it is requested.

    Args:
        day: Invalid second day.
        error: Expected explanation.
    """
    results = simulate(single_parcel(), [BUCKET], [0], [PULSE, day], initial_soil_mm=0)
    assert next(results).rainfall_m3 == 20
    with pytest.raises(ValueError, match=error):
        next(results)


def test_invalid_scenario() -> None:
    """Reject ambiguous assignments and mismatched starting storage."""
    net = single_parcel()
    with pytest.raises(ValueError, match="cover_index"):
        next(simulate(net, [BUCKET], [-1], [PULSE], initial_soil_mm=0))
    with pytest.raises(ValueError, match="capacity"):
        next(simulate(net, [BUCKET], [0], [PULSE], initial_soil_mm=11))
    with pytest.raises(ValueError, match="runoff_shape"):
        next(
            simulate(
                net, [replace(BUCKET, runoff_shape=-1)], [0], [PULSE], initial_soil_mm=0
            )
        )


def test_spatial_weather_and_water_ledger_survive_reindexing() -> None:
    """Check a mixed landscape over a month using a separately calculated budget."""
    random = np.random.default_rng(105)
    rain = random.gamma(0.4, 18, size=(30, 3))
    demand = random.uniform(0, 6, size=(30, 3))
    profiles = random.dirichlet(np.ones(24), size=30)
    areas = np.array([1300.0, 4500.0, 2100.0])
    start = np.array([3.0, 15.0, 7.0])
    covers = [
        BUCKET,
        replace(
            BUCKET,
            soil_capacity_mm=60,
            runoff_shape=0.5,
            runon_mm_h=2,
            drainage_mm_day=1.5,
        ),
    ]
    flows = []
    for order in (np.arange(3), np.array([1, 2, 0])):
        # Parcel 1 receives half of parcel 0's runoff. The other half enters reach 0.
        old_to_new = np.argsort(order)
        network = DrainageNetwork(
            area_m2=areas[order],
            reach_count=2,
            drainage_reach=np.array([0, 0, 1])[order],
            to_parcels=FlowPaths(old_to_new[[0]], old_to_new[[1]], 0.5, 2),
            to_rivers=FlowPaths(old_to_new, [0, 0, 1], [0.5, 1, 1], [1, 4, 3]),
        )
        weather = (
            WeatherDay(rain_mm=r[order], reference_et_mm=d[order], runoff_profile=p)
            for r, d, p in zip(rain, demand, profiles, strict=True)
        )
        days = list(
            simulate(
                network,
                covers,
                np.array([0, 1, 0])[order],
                weather,
                initial_soil_mm=start[order],
            )
        )
        flows.append(np.concatenate([day.hourly_inflow_m3 for day in days]))
        inputs = (rain.sum(axis=0) + start) @ areas / 1000
        outputs = flows[-1].sum() + sum(day.evapotranspiration_m3 for day in days)
        stored = days[-1].soil_storage_m3 + days[-1].in_transit_m3
        assert outputs + stored == pytest.approx(inputs, rel=1e-12)
    np.testing.assert_allclose(flows[0], flows[1], rtol=1e-13, atol=1e-10)
