abstract type AbstractSurfaceHumidityFlux <: AbstractParameterization end

export SurfaceHumidityFlux

"""Composite surface humidity flux type that holds flux
for ocean and land (each of any type) separately. Fields are
$(TYPEDFIELDS)"""
@parameterized @kwdef struct SurfaceHumidityFlux{Ocean, Land} <: AbstractSurfaceHumidityFlux
    "[OPTION] Surface humidity flux parameterization for ocean surfaces"
    @component ocean::Ocean

    "[OPTION] Surface humidity flux parameterization for land surfaces"
    @component land::Land
end

Adapt.@adapt_structure SurfaceHumidityFlux

# abbreviate show for SurfaceHumidityFlux to avoid printing all fields of ocean and land albedo in the main show
Base.show(io::IO, SHF::SurfaceHumidityFlux) = show(io, SHF, values = false)

function SurfaceHumidityFlux(
        SG::SpectralGrid;
        ocean = SurfaceOceanHumidityFlux(SG),
        land = SurfaceLandHumidityFlux(SG)
    )
    return SurfaceHumidityFlux(; ocean, land)
end

# determine variables by combining ocean and land variables
variables(SHF::SurfaceHumidityFlux) = (
    ParameterizationVariable(:surface_humidity_flux, Grid2D(), desc = "Total surface humidity flux", units = "kg/m²/s"),
    variables(SHF.ocean)...,
    variables(SHF.land)...,
)

# initialize both
function initialize!(S::SurfaceHumidityFlux, model::PrimitiveWet)
    initialize!(S.ocean, model)
    initialize!(S.land, model)
    return nothing
end

# call first ocean flux then land flux
# order important as ocean sets the flux (=) and land accumulates (+=)
@propagate_inbounds function parameterization!(ij, vars, humidity_flux::SurfaceHumidityFlux, model)
    surface_humidity_flux!(ij, vars, humidity_flux.ocean, model)
    surface_humidity_flux!(ij, vars, humidity_flux.land, model)
    return nothing
end

export SurfaceOceanHumidityFlux
"""Humidity flux parameterization over ocean surfaces. Fields are $(TYPEDFIELDS)"""
@parameterized @kwdef struct SurfaceOceanHumidityFlux{NF, FI <: AbstractFluxIntegration} <: AbstractSurfaceHumidityFlux
    "[OPTION] Use drag coefficient from calculated following model.boundary_layer.drag"
    use_boundary_layer_drag::Bool = true

    "[OPTION] Or fixed drag coefficient for humidity flux over ocean"
    @param drag::NF = 0.9e-3 (bounds = 0 .. 1,)

    "[OPTION] Sea ice insulating surface humidity fluxes [1]"
    @param sea_ice_insulation::NF = 0.01 (bounds = 0 .. 1,)

    "[OPTION] Also exchange moisture with the SEA ICE SURFACE itself, not only with the ocean
    through it. `sea_ice_insulation` above correctly attenuates the OCEAN's pathway -- and the same
    attenuated flux feeds the slab ocean's own budget in ocean.jl, so it must stay as it is -- but
    it is the only turbulent pathway the model has: there is no sea-ice surface flux anywhere, so as
    the concentration approaches 1 the atmosphere's lowest layer receives no turbulent exchange at
    all and its humidity is set by advection alone. In reality ice does not merely cover the ocean,
    it REPLACES the ocean surface with a saturated ice surface that keeps exchanging at its own skin
    temperature, and that exchange is what holds polar boundary-layer air near saturation over ice.
    Measured over the sea ice pack: ERA5 sits at RH_ice 95-97% while this model without the term
    sits at 59-71%, and the dew-point depression is 2.7-2.9 K against 6.9-9.5 K.
    Off by default, which reproduces the previous behaviour exactly."
    sea_ice_surface_flux::Bool = false

    "[OPTION] Replace the `sea_ice_insulation` series resistance on the humidity flux with TILING:
    the atmosphere receives (1-c) of the open-water flux plus c of the ice-surface flux, and the ocean
    loses exactly its own open-water tile. Implies `sea_ice_surface_flux`.
    The series-resistance form is physically motivated for HEAT -- it reads as a conduction resistance
    through the ice, R_i/R_a = c/c_s, though c_s = 0.01 asserts R_i = 100 R_a at c = 1, i.e. 16.8 m of
    bare ice or 2.57 m of snow, where real columns imply c_s = 0.042 (2 m ice + 0.3 m snow) to 0.203
    (0.5 m ice + 0.05 m snow), so 4-20x too insulating and worst for thin Antarctic ice. For HUMIDITY
    it has no analogue at all: water vapour does not diffuse through sea ice. Moisture exchange over a
    partly ice-covered cell is a tile problem -- open water evaporates at q_sat,water(SST), ice
    sublimates at q_sat,ice(T_skin) -- and the same scaling was applied to heat and humidity alike.
    Energy left unaccounted is the ice sublimation itself, measured at 1.5-3 W/m2 on the Antarctic
    winter pack, 1-2% of the downward longwave there, because the absolute moisture deficit in air that
    cold is only 0.074 g/kg. HEAT is deliberately NOT changed by this option: its form is right in kind,
    its coefficient feeds the slab ocean budget, and a warmer surface layer pushes the ML sea ice
    component the opposite way from a moister one.
    Off by default."
    sea_ice_tiling::Bool = false

    "[OPTION] Time integration of the flux into the lowermost layer"
    time_integration::FI = DEFAULT_FLUX_INTEGRATION()
end

Adapt.@adapt_structure SurfaceOceanHumidityFlux
SurfaceOceanHumidityFlux(SG::SpectralGrid; time_integration = DEFAULT_FLUX_INTEGRATION(), kwargs...) =
    SurfaceOceanHumidityFlux{SG.NF, typeof(time_integration)}(; time_integration, kwargs...)
initialize!(::SurfaceOceanHumidityFlux, ::PrimitiveWet) = nothing

variables(::SurfaceOceanHumidityFlux) = (
    ParameterizationVariable(:surface_humidity_flux, Grid2D(), desc = "Ocean surface humidity flux", units = "kg/m²/s", namespace = :ocean),
)

@propagate_inbounds function surface_humidity_flux!(
        ij, vars, humidity_flux::SurfaceOceanHumidityFlux, model
    )

    surface = model.geometry.nlayers
    ts = time_stepper(model.time_stepping, :ocean)
    SST = get_prognostic_step(vars.prognostic.ocean.sea_surface_temperature, ts, humidity_flux)

    # SATURATION HUMIDITY OVER OCEAN
    pₛ = vars.parameterizations.surface_pressure[ij]                    # surface pressure [Pa]
    sat_humid_ocean = saturation_humidity(SST[ij], pₛ, model.atmosphere)

    ρ = vars.parameterizations.surface_air_density[ij]
    V₀ = vars.parameterizations.surface_wind_speed[ij]
    land_fraction = model.land_sea_mask.land_fraction[ij]
    surface_humid = get_prognostic_step(vars.grid.humidity, model.time_stepping, humidity_flux)[ij, surface]
    sea_ice_concentration = haskey(vars.prognostic.ocean, :sea_ice_concentration) ?
        vars.prognostic.ocean.sea_ice_concentration[ij] : zero(SST[ij])

    # drag coefficient either from SurfaceHumidityFlux or from a central drag coefficient
    d = vars.parameterizations.ocean.boundary_layer_drag_humidity[ij]
    drag_ocean = ifelse(humidity_flux.use_boundary_layer_drag, d, humidity_flux.drag)

    # SPEEDY documentation eq. 55/57, but remove the max( ,0) to allow for surface condensation
    conductance = ρ * drag_ocean * V₀   # = -∂flux/∂q [kg/m²/s]
    # the guard this tree keeps against upstream: a NaN sea surface temperature would otherwise
    # reach the atmosphere's tendency and the spectral transform would spread it globally
    flux_water = ifelse(isfinite(SST[ij]), conductance * (sat_humid_ocean - surface_humid),
                        zero(eltype(SST)))

    # ICE SURFACE → ATMOSPHERE, see the sea_ice_surface_flux option for why this is missing
    # otherwise. The skin temperature solved by the heat flux THIS step when that option is on;
    # zero means it is off or not yet solved, and then T_skin = T is the fallback this term was
    # first written with and validated against ERA5.
    flux_ice = zero(flux_water)
    if (humidity_flux.sea_ice_surface_flux || humidity_flux.sea_ice_tiling) && sea_ice_concentration > 0
        T_solved = vars.parameterizations.ocean.sea_ice_skin_temperature[ij]
        T_skin = T_solved > 0 ? T_solved : vars.parameterizations.surface_air_temperature[ij]
        sat_humid_ice = saturation_humidity_ice(T_skin, pₛ, model.atmosphere)
        flux_ice = sea_ice_concentration * conductance * (sat_humid_ice - surface_humid)
    end

    # the open-water pathway: either the series resistance (default) or its open-water tile
    insulation = 1 + sea_ice_concentration / humidity_flux.sea_ice_insulation
    flux_ocean = humidity_flux.sea_ice_tiling ?
        (1 - sea_ice_concentration) * flux_water : flux_water / insulation

    # damp explicit flux for stable time integration with thin lowermost layers, applied
    # before storing so that coupled ocean/land receive the flux the atmosphere receives.
    # The conductance the ATMOSPHERE sees is the open-water pathway's plus the ice tile's.
    conductance_atmos = humidity_flux.sea_ice_tiling ?
        conductance * ((1 - sea_ice_concentration) + sea_ice_concentration) :
        conductance / insulation + ifelse(flux_ice == 0, zero(conductance),
                                          sea_ice_concentration * conductance)
    damping = surface_flux_damping(humidity_flux.time_integration,
                                   (1 - land_fraction) * conductance_atmos, pₛ, model)
    flux_ocean *= damping
    flux_ice *= damping

    # store without weighting by land fraction for coupling -- the OCEAN's own pathway only, so it
    # loses exactly what its own tile gives up and the ice term never enters the slab ocean budget
    vars.parameterizations.ocean.surface_humidity_flux[ij] = flux_ocean

    flux_atmos = (flux_ocean + flux_ice) * (1 - land_fraction)   # weight by ocean fraction of mask

    # output/diagnose: ocean sets flux (=), land accumulates (+=)
    vars.parameterizations.surface_humidity_flux[ij] = flux_atmos

    # accumulate with += into end=lowermost layer total flux
    dqdt = get_tendency_step(vars.tendencies.grid.humidity, model.time_stepping, humidity_flux)
    dqdt[ij, surface] += surface_flux_to_tendency(flux_atmos, pₛ, model)
    return nothing
end

export SurfaceLandHumidityFlux
"""Humidity flux parameterization over land surfaces. Fields are $(TYPEDFIELDS)"""
@parameterized @kwdef struct SurfaceLandHumidityFlux{NF, FI <: AbstractFluxIntegration} <: AbstractSurfaceHumidityFlux
    "[OPTION] Use drag coefficient from calculated following model.boundary_layer.drag"
    use_boundary_layer_drag::Bool = true

    "[OPTION] Or fixed drag coefficient for humidity flux over land"
    @param drag::NF = 1.2e-3 (bounds = 0 .. 1,)

    "[OPTION] Snow insulation depth [m], e-folding depth controlling how snow insulates surface humidity fluxes"
    @param snow_insulation_depth::NF = 0.05 (bounds = 0 .. 1,)

    "[OPTION] Time integration of the flux into the lowermost layer"
    time_integration::FI = DEFAULT_FLUX_INTEGRATION()
end

Adapt.@adapt_structure SurfaceLandHumidityFlux
SurfaceLandHumidityFlux(SG::SpectralGrid; time_integration = DEFAULT_FLUX_INTEGRATION(), kwargs...) =
    SurfaceLandHumidityFlux{SG.NF, typeof(time_integration)}(; time_integration, kwargs...)
initialize!(::SurfaceLandHumidityFlux, ::PrimitiveWet) = nothing

variables(::SurfaceLandHumidityFlux) = (
    ParameterizationVariable(:surface_humidity_flux, Grid2D(), desc = "Land surface humidity flux", units = "kg/m²/s", namespace = :land),
)

@propagate_inbounds function surface_humidity_flux!(ij, vars, humidity_flux::SurfaceLandHumidityFlux, model)

    # TODO use a skin temperature?
    ts = time_stepper(model.time_stepping, :land)
    soil_temperature = get_prognostic_step(vars.prognostic.land.soil_temperature, ts, humidity_flux)
    T = soil_temperature[ij, 1]  # uppermost land layer with index 1
    snow_depth = get_prognostic_step(vars.prognostic.land.snow_depth, ts, humidity_flux)[ij]
    α = vars.parameterizations.land.soil_moisture_availability[ij]

    # SATURATION HUMIDITY OVER LAND
    pₛ = vars.parameterizations.surface_pressure[ij]                    # surface pressure [Pa]
    sat_humid_land = saturation_humidity(T, pₛ, model.atmosphere)

    ρ = vars.parameterizations.surface_air_density[ij]
    V₀ = vars.parameterizations.surface_wind_speed[ij]
    land_fraction = model.land_sea_mask.land_fraction[ij]
    surface = model.geometry.nlayers                    # indexing top to bottom
    surface_humid = get_prognostic_step(vars.grid.humidity, model.time_stepping, humidity_flux)[ij, surface]

    # drag coefficient either from SurfaceLandHumidityFlux or from a central drag coefficient
    d = vars.parameterizations.land.boundary_layer_drag_humidity[ij]
    drag_land = humidity_flux.use_boundary_layer_drag ? d : humidity_flux.drag

    # SPEEDY documentation eq. 55/57 but remove the max( ,0) to allow for surface condensation
    conductance = ρ * drag_land * V₀    # = -∂flux/∂q [kg/m²/s]
    flux_land = conductance * (α * sat_humid_land - surface_humid)

    # snow insulation: deeper snow ⇒ smaller flux (S / S₀ depth scaling)
    insulation = 1 + snow_depth / humidity_flux.snow_insulation_depth
    flux_land /= insulation

    # damp explicit flux for stable time integration with thin lowermost layers, applied
    # before storing so that coupled ocean/land receive the flux the atmosphere receives
    conductance /= insulation
    flux_land *= surface_flux_damping(humidity_flux.time_integration, land_fraction * conductance, pₛ, model)

    # store without weighting by land fraction for coupling
    vars.parameterizations.land.surface_humidity_flux[ij] = flux_land    # [kg/m²/s]
    flux_land *= land_fraction             # weight by land fraction of land-sea mask

    # output/diagnose: ocean sets flux (=), land accumulates (+=)
    vars.parameterizations.surface_humidity_flux[ij] += flux_land

    # accumulate with += into end=lowermost layer total flux
    dqdt = get_tendency_step(vars.tendencies.grid.humidity, model.time_stepping, humidity_flux)
    dqdt[ij, surface] += surface_flux_to_tendency(flux_land, pₛ, model)
    return nothing
end

export PrescribedOceanHumidityFlux
"""Prescribed humidity flux over ocean surfaces. Applies surface humidity flux from
`progn.ocean.surface_humidity_flux`. $(TYPEDFIELDS)"""
struct PrescribedOceanHumidityFlux <: AbstractSurfaceHumidityFlux end
Adapt.@adapt_structure PrescribedOceanHumidityFlux
PrescribedOceanHumidityFlux(::SpectralGrid) = PrescribedOceanHumidityFlux()
initialize!(::PrescribedOceanHumidityFlux, ::PrimitiveWet) = nothing

variables(::PrescribedOceanHumidityFlux) = (
    PrognosticVariable(:surface_humidity_flux, Grid2D(), desc = "Prescribed ocean surface humidity flux", units = "kg/m²/s", namespace = :ocean),
    ParameterizationVariable(:surface_humidity_flux, Grid2D(), desc = "Ocean surface humidity flux", units = "kg/m²/s", namespace = :ocean),
)

@propagate_inbounds function surface_humidity_flux!(ij, vars, humidity_flux::PrescribedOceanHumidityFlux, model)
    land_fraction = model.land_sea_mask.land_fraction[ij]
    pₛ = vars.parameterizations.surface_pressure[ij]    # surface pressure [Pa]
    surface = model.geometry.nlayers

    # read in a prescribed flux
    flux_ocean = vars.prognostic.ocean.surface_humidity_flux[ij]

    # store without weighting by land fraction for coupling
    vars.parameterizations.ocean.surface_humidity_flux[ij] = flux_ocean
    flux_ocean *= (1 - land_fraction)                   # weight by ocean fraction of land-sea mask

    # output/diagnose: ocean sets flux (=), land accumulates (+=)
    vars.parameterizations.surface_humidity_flux[ij] = flux_ocean

    # accumulate with += into end=lowermost layer total flux
    dqdt = get_tendency_step(vars.tendencies.grid.humidity, model.time_stepping, humidity_flux)
    dqdt[ij, surface] += surface_flux_to_tendency(flux_ocean, pₛ, model)
    return nothing
end

export PrescribedLandHumidityFlux
"""Prescribed humidity flux over land surfaces. Applies surface humidity flux from
`progn.land.surface_humidity_flux`. $(TYPEDFIELDS)"""
struct PrescribedLandHumidityFlux <: AbstractSurfaceHumidityFlux end
Adapt.@adapt_structure PrescribedLandHumidityFlux
PrescribedLandHumidityFlux(::SpectralGrid) = PrescribedLandHumidityFlux()
initialize!(::PrescribedLandHumidityFlux, ::PrimitiveWet) = nothing

variables(::PrescribedLandHumidityFlux) = (
    PrognosticVariable(:surface_humidity_flux, Grid2D(), desc = "Prescribed land surface humidity flux", units = "kg/m²/s", namespace = :land),
    ParameterizationVariable(:surface_humidity_flux, Grid2D(), desc = "Land surface humidity flux", units = "kg/m²/s", namespace = :land),
)

@propagate_inbounds function surface_humidity_flux!(ij, vars, humidity_flux::PrescribedLandHumidityFlux, model)
    land_fraction = model.land_sea_mask.land_fraction[ij]
    pₛ = vars.parameterizations.surface_pressure[ij]       # surface pressure [Pa]
    surface = model.geometry.nlayers

    # read in a prescribed flux
    flux_land = vars.prognostic.land.surface_humidity_flux[ij]

    # store without weighting by land fraction for coupling
    vars.parameterizations.land.surface_humidity_flux[ij] = flux_land
    flux_land *= land_fraction                  # weight by ocean fraction of land-sea mask

    # output/diagnose: ocean sets flux (=), land accumulates (+=)
    vars.parameterizations.surface_humidity_flux[ij] += flux_land

    # accumulate with += into end=lowermost layer total flux
    dqdt = get_tendency_step(vars.tendencies.grid.humidity, model.time_stepping, humidity_flux)
    dqdt[ij, surface] += surface_flux_to_tendency(flux_land, pₛ, model)
    return nothing
end
