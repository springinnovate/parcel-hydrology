# Parcel hydrology

Compare land cover scenarios on one drainage network. The Python model calculates
daily soil water and routes runoff between parcels every hour. An optional driver
runs the [MGB-core inertial river solver](https://github.com/hge-iph/mgb-core)
to estimate hourly discharge, water level and water surface area.

This research implementation starts with prepared parcel and river data.
The example parameters and weather are synthetic. Local flood decisions require
calibration and checks against observations.

## Run the land cover example

Use Python 3.11 or newer in a virtual environment. From the repository root, run

```sh
python -m pip install -e ".[dev]"
python examples/compare_land_cover.py
python -m pytest -q
```

[The example](examples/compare_land_cover.py) keeps weather, starting soil water,
parcel areas and connections fixed. It compares pasture with two ways to convert
100 hectares to forest. The parcel beside the river can absorb water arriving
from uphill. A parcel's position therefore affects the water delivered to a reach.
The first run includes Numba compilation.

## Add river routing

The optional native build uses a separate checkout of MGB-core. The tested
combination is Linux, GNU Fortran 13 with OpenMP and the commit below.
From the repository root, run

```sh
git clone https://github.com/hge-iph/mgb-core.git ../mgb-core
git -C ../mgb-core checkout --detach 3a20d8246ee9cc7b49e702388e1c282b668b0839
sh native/build.sh ../mgb-core
python examples/compare_land_cover.py --mgb build/parcel-mgb
python -m pytest -q
```

The three live solver tests skip when no executable is present. Set
`PARCEL_MGB` to select an existing build for tests and the benchmark.
The [driver](native/parcel_mgb.f90) links the upstream modules at build time.
See the [MGB-core license](https://github.com/hge-iph/mgb-core/blob/3a20d8246ee9cc7b49e702388e1c282b668b0839/LICENSE).

## Prepare a scenario

- Build a [DrainageNetwork](src/parcel_hydrology/network.py) once. Supply parcel
  areas in m², one receiving reach for slow drainage per parcel, and surface
  connections to parcels and rivers. Indices start at zero. Outgoing fractions
  across both connection tables must total one for every parcel.
- Pass a table of soil and vegetation combinations and an index per parcel to
  [simulate](src/parcel_hydrology/model.py). Each call starts with its own
  initial soil water and empty surface paths. Use the same warm-up weather and
  exclude the warm-up period from comparisons.
- Supply consecutive days of rain and reference evapotranspiration in mm,
  either uniform or by parcel. Each day needs 24 fractions that distribute
  generated runoff in time. Changing the assumed timing can change peak flows.
- Sum `hourly_inflow_m3` over a season to measure water delivered by parcels
  to each reach. Each block has 24 rows and one column per reach. Count local
  contributions once. Water still in soil or transit can arrive next season.
- Pass successive blocks to [route_mgb](src/parcel_hydrology/mgb.py) in reach
  order. Each run uses a new process and temporary working directory. All hours
  run continuously, including warm-up. The returned arrays are end-of-hour
  snapshots. Use the water level series with a locally established threshold
  for exceedance counts. Water area includes the channel.

## Interpret the calculations

Surface runoff follows the [ARNO relation in MGB](https://github.com/hge-iph/mgb-core/blob/3a20d8246ee9cc7b49e702388e1c282b668b0839/src/hydrology/catchment.f90).
The land model simplifies other processes. Slow drainage is proportional to
initial daily soil saturation and reaches the river uniformly over 24 hours.
Actual evapotranspiration is limited by available soil water.

Each surface path is a linear reservoir. Its time constant in hours is scaled by
the source cover. Water released to a parcel enters the next hour's calculation.
Absorption is limited by the receiving soil's free capacity and hourly infiltration
rate. The daily budget checks rain plus initial storage against evapotranspiration,
river deliveries and final storage, including water still travelling.

MGB takes adaptive hydraulic steps within each hour. The coupling is one-way.
It excludes floodplain feedback to parcels, separate open-water weather fluxes,
reservoir operations and lateral floodplain connections. End-of-hour discharge
is instantaneous. Integrating those snapshots only approximates outlet yield.

To time one synthetic year with 500,000 parcels and 910 reaches of 10 km each,
run `python examples/benchmark.py` after the native build. The
[benchmark](examples/benchmark.py) excludes compilation and reports network
preparation separately. Its regular synthetic connections do not represent a
specific basin or include terrain processing.
