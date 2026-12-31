"""Run continuous land water balances and deliver hourly inflows to river reaches."""

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from ._inputs import Floats, indices, values
from ._routing import SurfaceRouting
from .network import DrainageNetwork


@dataclass(frozen=True, slots=True, kw_only=True)
class LandCover:
    """Specify one soil and vegetation combination in a scenario's lookup table.

    Attributes:
        soil_capacity_mm: Maximum soil water depth, strictly positive.
        runoff_shape: Nonnegative ARNO shape parameter. Zero gives a uniform bucket.
        drainage_mm_day: Daily slow drainage rate at saturation, in mm.
        et_coefficient: Multiplier on the reference evapotranspiration demand.
        runon_mm_h: Maximum incoming surface water absorbed per hour, in mm.
        travel_factor: Positive multiplier on outgoing surface travel times.
    """

    soil_capacity_mm: float
    runoff_shape: float
    drainage_mm_day: float
    et_coefficient: float
    runon_mm_h: float
    travel_factor: float = 1.0


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class WeatherDay:
    """Describe one consecutive day of weather and the timing of fast runoff.

    Attributes:
        rain_mm: Nonnegative daily precipitation, uniform or one value per parcel.
        reference_et_mm: Nonnegative daily reference evapotranspiration, uniform
            or one value per parcel.
        runoff_profile: 24 nonnegative fractions summing to one, starting at
            midnight. This explicitly assigns timing to the daily runoff total.
    """

    rain_mm: ArrayLike
    reference_et_mm: ArrayLike
    runoff_profile: ArrayLike


@dataclass(frozen=True, slots=True, eq=False)
class DailyResult:
    """Report a day of lateral inflow and the parcel water budget in cubic metres.

    Attributes:
        hourly_inflow_m3: Volumes delivered to each reach, shape (24, reach_count).
            Divide by 3,600 to obtain hourly mean inflow in cubic metres per second.
        rainfall_m3: Total rain over all parcels.
        evapotranspiration_m3: Actual water loss to the atmosphere.
        runoff_m3: Locally generated surface runoff before routing.
        drainage_m3: Slow soil drainage included in the inflow.
        reinfiltration_m3: Water absorbed by receiving parcels from surface run-on.
        soil_storage_m3: Water in all parcel soils at the end of the day.
        in_transit_m3: Water on paths or waiting at parcel boundaries at midnight.
        balance_error_m3: Initial storage plus rain minus evaporation, river
            deliveries and ending storage. Internal transfers cancel.
    """

    hourly_inflow_m3: Floats
    rainfall_m3: float
    evapotranspiration_m3: float
    runoff_m3: float
    drainage_m3: float
    reinfiltration_m3: float
    soil_storage_m3: float
    in_transit_m3: float
    balance_error_m3: float


def _surface_runoff(
    rain: Floats, soil: Floats, capacity: Floats, shape: Floats
) -> Floats:
    """Apply the ARNO variable contributing area relation used in MGB.

    Args:
        rain: Daily precipitation in mm.
        soil: Previous soil storage in mm.
        capacity: Maximum soil storage in mm.
        shape: Runoff shape parameter for each parcel.

    Returns:
        Surface runoff in mm, bounded by available rain and soil capacity.
    """
    deficit = capacity - soil
    exponent = 1.0 + shape
    remainder = np.maximum(
        (deficit / capacity) ** (1.0 / exponent) - rain / (exponent * capacity), 0.0
    )
    excess = rain - deficit
    # For a uniform bucket, compute the overflow directly. Subtracting two
    # estimates of the remaining capacity can create spurious trickle flows.
    overflow = np.maximum(excess, 0.0)
    variable = np.clip(excess + capacity * remainder**exponent, overflow, rain)
    return np.where(shape == 0, overflow, variable)


def simulate(
    network: DrainageNetwork,
    covers: Sequence[LandCover],
    cover_index: ArrayLike,
    weather: Iterable[WeatherDay],
    *,
    initial_soil_mm: ArrayLike,
) -> Iterator[DailyResult]:
    """Simulate one scenario on a prepared network, consuming weather one day at a time.

    Each call starts with empty surface paths. To compare land cover, reuse the
    network, initial soil depths and weather, changing only the cover indices.
    Pass a fresh iterator for each run if the input weather can be consumed once.

    Args:
        network: Fixed parcel areas, connections and receiving reaches.
        covers: Parameter table for the soil and cover combinations.
        cover_index: Zero-based row in covers per parcel, in network order.
        weather: Consecutive days of precipitation, demand and runoff timing.
        initial_soil_mm: Starting water depth, uniform or one value per parcel.
            Must fit the capacity of every assigned cover.

    Yields:
        One independent result per input day, in order. Soil moisture and water
        in transit persist between days, even when precipitation stops.

    Raises:
        ValueError: When a parameter, assignment, initial condition or weather
            value violates its documented contract, checked as data is consumed.
        ArithmeticError: When numerical overflow or an unclosed water balance
            prevents a usable result.
    """
    count = network.area_m2.size
    selected = indices(cover_index, "cover_index", size=count)
    if (selected >= len(covers)).any():
        raise ValueError("cover_index refers to an unknown land cover")
    capacity = values(
        [c.soil_capacity_mm for c in covers], "soil_capacity_mm", positive=True
    )[selected]
    shape = values([c.runoff_shape for c in covers], "runoff_shape")[selected]
    drainage_rate = values([c.drainage_mm_day for c in covers], "drainage_mm_day")[
        selected
    ]
    et_factor = values([c.et_coefficient for c in covers], "et_coefficient")[selected]
    infiltration = values([c.runon_mm_h for c in covers], "runon_mm_h")[selected]
    travel = values([c.travel_factor for c in covers], "travel_factor", positive=True)[
        selected
    ]
    soil = values(initial_soil_mm, "initial_soil_mm", size=count)
    if (soil > capacity).any():
        raise ValueError("initial_soil_mm exceeds the assigned soil capacity")

    m3_per_mm = network.area_m2 / 1000.0
    routing = SurfaceRouting(network, travel, infiltration * m3_per_mm)
    start_storage = float(np.sum(soil * m3_per_mm))

    for day in weather:
        rain = values(day.rain_mm, "rain_mm", size=count)
        demand = values(day.reference_et_mm, "reference_et_mm", size=count)
        profile = values(day.runoff_profile, "runoff_profile", size=24)
        if abs(profile.sum() - 1) > 1e-12:
            raise ValueError("runoff_profile must sum to one")

        with np.errstate(over="raise", invalid="raise", divide="raise"):
            runoff = _surface_runoff(rain, soil, capacity, shape)
            drainage = np.minimum(soil, drainage_rate * (soil / capacity))
            available = (soil - drainage) + (rain - runoff)
            actual_et = np.minimum(available, et_factor * demand)
            soil = np.minimum(available - actual_et, capacity)

            # Release slow drainage uniformly. Only surface runoff follows paths.
            drainage_volumes = drainage * m3_per_mm
            by_reach = np.bincount(
                network.drainage_reach, drainage_volumes, minlength=network.reach_count
            )
            inflow = np.tile(by_reach / 24, (24, 1))
            runoff_volumes = runoff * m3_per_mm
            space = (capacity - soil) * m3_per_mm
            remaining = space.copy()
            transit = routing.route_day(runoff_volumes, profile, remaining, inflow)
            absorbed = space - remaining
            soil = np.minimum(soil + absorbed / m3_per_mm, capacity)

            rainfall = float(np.sum(rain * m3_per_mm))
            evaporation = float(np.sum(actual_et * m3_per_mm))
            stored = float(np.sum(soil * m3_per_mm))
            inputs = start_storage + rainfall
            residual = inputs - evaporation - float(inflow.sum()) - stored - transit
            if not np.isfinite(residual) or abs(residual) > 1e-8 + 1e-10 * inputs:
                raise ArithmeticError(f"Parcel water balance failed by {residual:g} m³")
            start_storage = stored + transit
        inflow.flags.writeable = False
        yield DailyResult(
            hourly_inflow_m3=inflow,
            rainfall_m3=rainfall,
            evapotranspiration_m3=evaporation,
            runoff_m3=float(runoff_volumes.sum()),
            drainage_m3=float(drainage_volumes.sum()),
            reinfiltration_m3=float(absorbed.sum()),
            soil_storage_m3=stored,
            in_transit_m3=transit,
            balance_error_m3=residual,
        )
