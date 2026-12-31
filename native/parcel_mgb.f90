! Route hourly reach inflows with the unmodified MGB-core inertial solver.
! One process owns one scenario, isolating MGB's module-level state.
program parcel_mgb
    use iso_fortran_env, only: int32, real64
    use config, only: catchment_count, model_timestep, thread_count, first_subbasin, last_subbasin, &
        courant_alpha, downstream_water_surface_slope, pseudo_2d_enabled, overland_flow_width, overland_manning_n
    use attributes, only: allocate_attributes, catchment_subbasin, catchment_area, river_length, &
        river_width, river_slope, n_manning, downstream_catchment, bankfull_depth, floodplain_point_count, &
        floodplain_bottom_elevation, floodplain_elevation, floodplain_area
    use forcing, only: allocate_forcing, precipitation
    use parameters, only: allocate_parameters, reference_q, reservoir_index_by_catchment, &
        reservoir_start_timestep, upstream_topology
    use state, only: allocate_state, catchment_q_current, inertial_q, current_flooded_area, &
        potential_open_water_et, floodplain_infiltration, et_output, open_water_et_output, &
        total_water_storage, water_surface_elevation
    use river_inertial, only: prepare_inertial_routing, initialize_inertial_routing, route_inertial_flow
    implicit none

    integer :: geometry, inflows, results
    integer(int32) :: reach, level, hour, hours, downstream
    integer(int32), allocatable :: incoming(:)
    real(real64), allocatable :: volume_m3(:)

    open(newunit=geometry, file='network.txt', action='read', status='old')
    read(geometry, *) catchment_count, hours, downstream_water_surface_slope
    model_timestep = 3600.0
    courant_alpha = 0.15_real64
    thread_count = 2
    first_subbasin = 1
    last_subbasin = 1
    pseudo_2d_enabled = 0
    overland_flow_width = 0
    overland_manning_n = 0

    ! Use one subbasin. Only the channel and floodplain state is advanced here.
    call allocate_attributes(catchment_count, 1)
    call allocate_forcing(catchment_count, 0, 1)
    call allocate_parameters(catchment_count, 1, 1, 1, 1, 1, 1)
    call allocate_state(catchment_count, 1, 1)
    allocate(volume_m3(catchment_count), incoming(catchment_count))
    incoming = 0
    catchment_subbasin = 1
    reservoir_index_by_catchment = 0
    reservoir_start_timestep = 0
    do reach = 1, catchment_count
        read(geometry, *) downstream, catchment_area(reach), river_length(reach), river_width(reach), &
            river_slope(reach), n_manning(reach), floodplain_bottom_elevation(reach), bankfull_depth(reach), &
            reference_q(reach), floodplain_point_count(reach)
        downstream_catchment(reach) = downstream
        if (downstream > 0) then
            incoming(downstream) = incoming(downstream) + 1
            if (incoming(downstream) >= size(upstream_topology, 2)) error stop 'Too many tributaries for MGB'
        end if
        if (floodplain_point_count(reach) > size(floodplain_area, 1)) error stop 'Too many floodplain levels for MGB'
        do level = 1, floodplain_point_count(reach)
            read(geometry, *) floodplain_elevation(level, reach), floodplain_area(level, reach)
        end do
    end do
    close(geometry)
    call prepare_inertial_routing()
    call initialize_inertial_routing()

    ! The parcel model owns the vertical balance. Do not add rainfall a second time.
    precipitation = 0
    potential_open_water_et = 0
    floodplain_infiltration = 0
    open(newunit=inflows, file='inflow.bin', action='read', status='old', access='stream', form='unformatted')
    open(newunit=results, file='river.bin', action='write', status='new', access='stream', form='unformatted')
    do hour = 1, hours
        read(inflows) volume_m3
        catchment_q_current = volume_m3 / 3600.0_real64
        et_output = 0
        open_water_et_output = 0
        total_water_storage = 0
        call route_inertial_flow(hour)
        write(results) inertial_q, water_surface_elevation, current_flooded_area
    end do
    close(inflows)
    close(results)
end program parcel_mgb
