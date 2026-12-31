#!/bin/sh
# Build only the pinned MGB modules used by the hourly driver.
set -eu
core=${1:?Pass the path to the MGB-core checkout}/src
mkdir -p build
"${FC:-gfortran}" -O3 -fopenmp -ffree-line-length-none -fcheck=bounds \
    -ffpe-trap=invalid,zero,overflow -Jbuild \
    "$core/common/interpolation.f90" \
    "$core/vars/config.f90" "$core/vars/attributes.f90" \
    "$core/vars/forcing.f90" "$core/vars/parameters.f90" "$core/vars/state.f90" \
    "$core/hydrology/river_inertial.f90" native/parcel_mgb.f90 \
    -o build/parcel-mgb
