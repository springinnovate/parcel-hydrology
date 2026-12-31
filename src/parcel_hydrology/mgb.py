"""Run the MGB-core inertial solver in an isolated process for each scenario."""

import subprocess
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from graphlib import TopologicalSorter
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numpy.typing import ArrayLike

from ._inputs import Floats, values


@dataclass(frozen=True, slots=True, kw_only=True)
class RiverReach:
    """Describe a reach and its floodplain in the units used by MGB-core.

    Attributes:
        downstream: Index of the receiving reach, or None at a basin outlet.
        area_km2: Local catchment area, including the river.
        length_km: Channel length in kilometres.
        width_m: Channel width in metres.
        slope: Positive bed slope in metres per metre.
        manning_n: Positive Manning roughness coefficient.
        bank_elevation_m: Bank elevation in integer metres in a shared datum.
        bankfull_depth_m: Depth from channel bed to bank in metres.
        floodplain: Pairs of integer elevation in metres and inundated area in
            square kilometres, in rising order above the bank. Areas cannot shrink.
        initial_flow_m3_s: Nonnegative initial discharge in cubic metres per second.
    """

    downstream: int | None
    area_km2: float
    length_km: float
    width_m: float
    slope: float
    manning_n: float
    bank_elevation_m: int
    bankfull_depth_m: float
    floodplain: tuple[tuple[int, float], ...]
    initial_flow_m3_s: float


@dataclass(frozen=True, slots=True, eq=False)
class RiverResult:
    """Return end-of-hour MGB states, indexed by hour then by reach.

    Attributes:
        discharge_m3_s: Instantaneous signed downstream flow in cubic metres
            per second. Backwater may reverse its direction.
        water_level_m: Water surface elevation in the reach datum, in metres.
        water_area_km2: Water surface area including the channel, in square
            kilometres. This includes water present below bankfull depth.
    """

    discharge_m3_s: Floats
    water_level_m: Floats
    water_area_km2: Floats


def _check_network(reaches: Sequence[RiverReach]) -> None:
    """Validate hydraulic geometry, connectivity and MGB's native table limits.

    Args:
        reaches: Reaches in lateral inflow column order.

    Raises:
        ValueError: For a loop, invalid index, geometry, stage curve or confluence.
    """
    if len(reaches) == 0:
        raise ValueError("Supply at least one river reach")
    topology: TopologicalSorter[int] = TopologicalSorter()
    incoming = [0] * len(reaches)
    for index, reach in enumerate(reaches):
        target = reach.downstream
        if target is not None:
            if type(target) is not int or not 0 <= target < len(reaches):
                raise ValueError(f"Reach {index} has an unknown downstream reach")
            incoming[target] += 1
            if incoming[target] > 9:
                raise ValueError(
                    f"MGB accepts at most nine tributaries at reach {target}"
                )
            topology.add(target, index)
        dimensions = values(
            [
                reach.area_km2,
                reach.length_km,
                reach.width_m,
                reach.slope,
                reach.manning_n,
                reach.bankfull_depth_m,
            ],
            f"Reach {index} dimensions",
            positive=True,
        )
        if not np.isfinite(reach.initial_flow_m3_s) or reach.initial_flow_m3_s < 0:
            raise ValueError("Initial river flow must be finite and nonnegative")
        if (
            dimensions.max() > np.finfo(np.float32).max
            or dimensions.min() < np.finfo(np.float32).tiny
            or reach.initial_flow_m3_s > np.finfo(np.float32).max
        ):
            raise ValueError(f"Reach {index} exceeds MGB single precision")
        if not 1 <= len(reach.floodplain) <= 100:
            raise ValueError("MGB requires 1 to 100 floodplain levels")
        heights = [reach.bank_elevation_m, *(h for h, _ in reach.floodplain)]
        if any(type(h) is not int or not -(2**31) <= h < 2**31 for h in heights):
            raise ValueError("MGB requires elevations in integer metres")
        if any(b <= a for a, b in pairwise(heights)):
            raise ValueError("Floodplain elevations must increase above bank elevation")
        water_areas = values(
            [a for _, a in reach.floodplain], "Floodplain area", positive=True
        )
        if (
            (np.diff(water_areas) < 0).any()
            or water_areas[-1] > reach.area_km2
            or water_areas[0] < reach.width_m * reach.length_km / 1000
        ):
            raise ValueError(
                "Floodplain areas must be nondecreasing and fit between channel and catchment area"
            )
    topology.prepare()


def _write_inflows(path: Path, blocks: Iterable[ArrayLike], reach_count: int) -> int:
    """Stream contiguous hourly volume blocks to the native driver.

    Args:
        path: New file inside this simulation's working directory.
        blocks: Arrays of cubic metres by hour and reach.
        reach_count: Number of columns required by the river network.

    Returns:
        Total number of hours written.

    Raises:
        ValueError: If data are empty, nonfinite, negative or misaligned.
        OSError: If the temporary inflow file cannot be written.
    """
    hours = 0
    with path.open("wb") as stream:
        for block in blocks:
            raw = np.asarray(block)
            if (
                raw.ndim != 2
                or raw.shape[1] != reach_count
                or raw.dtype.kind not in "iuf"
            ):
                raise ValueError(
                    "Supply numeric hourly inflow blocks with one column per reach"
                )
            data = np.asarray(raw, dtype=np.float64)
            if not np.isfinite(data).all() or (data < 0).any():
                raise ValueError("Hourly river inflows must be finite and nonnegative")
            data.tofile(stream)
            hours += data.shape[0]
    if not hours:
        raise ValueError("Supply at least one hour of inflow")
    return hours


def route_mgb(
    reaches: Sequence[RiverReach],
    hourly_inflow_m3: Iterable[ArrayLike],
    *,
    executable: Path,
    outlet_slope: float,
) -> RiverResult:
    """Route consecutive blocks of lateral inflow through one continuous MGB run.

    Args:
        reaches: Channel geometry in the same order as the inflow columns.
        hourly_inflow_m3: Iterable of (hours, reaches) arrays. For example, pass
            each DailyResult's hourly_inflow_m3. These are volumes, not rates.
        executable: Trusted, locally built parcel-mgb driver for this machine.
        outlet_slope: Downstream water surface slope in metres per metre.
            Zero applies MGB's fixed bankfull water level at basin outlets.

    Returns:
        Hourly hydraulic snapshots for all reaches, in input order. This one-way
        coupling omits two-way floodplain infiltration and open-water weather fluxes.

    Raises:
        ValueError: If network geometry or inflow blocks are invalid.
        OSError: If the driver or its temporary files are inaccessible.
        subprocess.CalledProcessError: If the native calculation fails.
        ArithmeticError: If output is incomplete or physically invalid.
    """
    _check_network(reaches)
    if not np.isfinite(outlet_slope) or outlet_slope < 0:
        raise ValueError("Outlet slope must be finite and nonnegative")
    with TemporaryDirectory(prefix="parcel-river-") as tmp:
        folder = Path(tmp)
        hours = _write_inflows(folder / "inflow.bin", hourly_inflow_m3, len(reaches))
        with (folder / "network.txt").open("w", encoding="ascii") as geometry:
            print(len(reaches), hours, outlet_slope, file=geometry)
            for reach in reaches:
                # MGB counts from one and uses -1 for an external outlet.
                target = -1 if reach.downstream is None else reach.downstream + 1
                print(
                    target,
                    reach.area_km2,
                    reach.length_km,
                    reach.width_m,
                    reach.slope,
                    reach.manning_n,
                    reach.bank_elevation_m,
                    reach.bankfull_depth_m,
                    reach.initial_flow_m3_s,
                    len(reach.floodplain),
                    file=geometry,
                )
                for height, area in reach.floodplain:
                    print(height, area, file=geometry)
        subprocess.run([executable.resolve()], cwd=folder, check=True)
        output = folder / "river.bin"
        if output.stat().st_size != hours * 3 * len(reaches) * 8:
            raise ArithmeticError("Unexpected number of hourly MGB records")
        records = np.fromfile(output, dtype=np.float64).reshape(hours, 3, len(reaches))
    if not np.isfinite(records).all() or (records[:, 2] < 0).any():
        raise ArithmeticError("MGB returned nonfinite results or a negative water area")
    records.flags.writeable = False
    return RiverResult(records[:, 0], records[:, 1], records[:, 2])
