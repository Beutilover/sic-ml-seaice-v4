abstract type AbstractSurfaceHeatFlux <: AbstractParameterization end

export SurfaceHeatFlux

"""Composite surface (sensible) heat flux type that holds flux
for ocean and land (each of any type) separately. Fields are
$(TYPEDFIELDS)"""
@parameterized @kwdef struct SurfaceHeatFlux{Ocean, Land} <: AbstractSurfaceHeatFlux
    @component ocean::Ocean = SurfaceOceanHeatFlux()
    @component land::Land = SurfaceLandHeatFlux()
end

Adapt.@adapt_structure SurfaceHeatFlux

# abbreviate show for SurfaceHeatFlux to avoid printing all fields of ocean and land albedo in the main show
Base.show(io::IO, SHF::SurfaceHeatFlux) = show(io, SHF, values = false)

# generator function
function SurfaceHeatFlux(
        SG::SpectralGrid;
        ocean = SurfaceOceanHeatFlux(SG),
        land = SurfaceLandHeatFlux(SG)
    )
    return SurfaceHeatFlux(; ocean, land)
end

# determine variables by combining ocean and land variables
variables(SHF::SurfaceHeatFlux) = (
    ParameterizationVariable(:sensible_heat_flux, Grid2D(), desc = "Total surface sensible heat flux", units = "W/m^2"),
    variables(SHF.ocean)...,
    variables(SHF.land)...,
)

function initialize!(S::SurfaceHeatFlux, model::PrimitiveEquation)
    initialize!(S.ocean, model)
    initialize!(S.land, model)
    return nothing
end

# call first ocean flux then land flux
@propagate_inbounds function parameterization!(ij, vars, heat_flux::SurfaceHeatFlux, model)
    surface_heat_flux!(ij, vars, heat_flux.ocean, model)
    surface_heat_flux!(ij, vars, heat_flux.land, model)
    return nothing
end

export SurfaceOceanHeatFlux

"""Surface sensible heat flux parameterization over ocean. Calculates the 
turbulent exchange of sensible heat between the ocean surface and the atmosphere
based on temperature differences and wind speed. Uses bulk aerodynamic formulas
with drag coefficients. Fields are $(TYPEDFIELDS)"""
@parameterized @kwdef struct SurfaceOceanHeatFlux{NF, FI <: AbstractFluxIntegration} <: AbstractSurfaceHeatFlux
    "[OPTION] Use drag coefficient from calculated following model.boundary_layer.drag"
    use_boundary_layer_drag::Bool = true

    "[OPTION] Or fixed drag coefficient for heat fluxes over ocean"
    @param drag::NF = 0.9e-3 (bounds = Nonnegative,)

    "[OPTION] Sea ice insulating surface heat fluxes [1]"
    @param sea_ice_insulation::NF = 0.01 (bounds = Positive,)

    "[OPTION] Split the single `sea_ice_insulation` series resistance into the two physically distinct
    pathways it conflates: LEAD VENTILATION, which is a tile of weight (1-c) carrying the full
    air-sea flux, and CONDUCTION THROUGH THE ICE, which is a resistance on the remaining fraction c.
    One coefficient cannot represent both, and the combined form collapses far too fast with
    concentration: at c = 0.5 it passes 1/51 of the flux where the two pathways give 0.505.
    The split agrees with the current form EXACTLY at both endpoints -- at c = 0 both pass everything,
    at c = 1 both pass 1/(1 + 1/c_s) -- so it changes only partially ice-covered cells and leaves the
    meaning of `sea_ice_insulation` -- at full cover only c_s of the flux gets through -- untouched.
    Unlike the humidity case the series-resistance form is right in KIND here, since heat really does
    conduct through ice; its calibration is a separate matter, and cannot be fixed properly at all
    without an ice THICKNESS, which this model does not carry: R_i/R_a = h/(k R_a) makes the correct
    c_s 0.042 for a 2 m Arctic column with 0.3 m snow but 0.203 for 0.5 m Antarctic ice with 0.05 m,
    against the coded 0.01, which corresponds to 16.8 m of bare ice.
    Both pathways draw on the ocean, so the stored ocean flux carries the same total and the slab
    ocean budget in ocean.jl stays consistent automatically.
    Off by default."
    sea_ice_tiling::Bool = false

    "[OPTION] Diagnose a SEA-ICE SKIN TEMPERATURE from the surface energy balance and use it, instead
    of the sea surface temperature, wherever the ice surface's own temperature is needed. Implies
    `sea_ice_tiling`. This removes a hidden contradiction: without it the same ice surface is at the
    SST (271.4 K on the winter pack) for the upward longwave and the sensible flux but at the air
    temperature (245.5 K) for the ice-tile moisture flux, and the longwave version is unattenuated, so
    the pack radiates 301.3 W/m2 where an ice surface radiates 204.8 -- a 96.5 W/m2 error, the largest
    single term in the surface budget.
    The skin layer has zero heat capacity and is in instantaneous equilibrium, as in Viterbo and
    Beljaars (1995) and the IFS/TESSEL tiled scheme, which likewise gives every tile its own skin
    temperature and bases the surface vapour pressure on it:

        (1-a)Rsd + Rld - eps*sig*T^4 + K_h*(T_air - T) + Ls*K_q*(q_air - q_sat,ice(T)) + L*(T_f - T) = 0

    solved by Newton from T_air and capped at `surface_melting_temperature`, which is the standard
    treatment of surface melt. `L` is the skin-layer conductivity, which is what replaces an explicit ice
    THICKNESS this model does not carry; conduction goes as 1/h so the area mean is dominated by the
    thin tail and an effective value is the right object anyway (for illustrative distributions,
    2.6-2.9x what the mean thickness gives), which is why the literature treats it as an empirical
    tile-dependent parameter rather than deriving it.
    Verified offline against ERA5's recovered skin temperature (sigma*T^4 = rld - rls) on the Antarctic
    winter pack, 246.40 K: this balance gives 243.11 K at L = 0.118 (the value implied by the coded
    `sea_ice_insulation`), 0.496 (a 2 m Arctic column) -> 243.76, 1.204 -> 244.90 and 2.397 (0.5 m
    Antarctic ice with 0.05 m snow) -> 246.59, i.e. 0.19 K from the observation. A single value cannot
    serve both hemispheres -- the same compromise the AMIP-era models made by prescribing ice thickness
    per hemisphere.
    Off by default."
    sea_ice_skin_temperature::Bool = false

    "[OPTION] Skin-layer conductivity for sea ice [W/m^2/K], the conduction term in the skin balance.
    2.4 corresponds to 0.5 m of ice under 0.05 m of snow, calibrated as above for the Antarctic; a 2 m
    Arctic column with 0.3 m of snow would be about 0.5."
    @param skin_conductivity::NF = 2.4 (bounds = Positive,)

    "[OPTION] Albedo of the sea-ice tile used in the skin balance; must match the albedo scheme's
    `albedo_ice` or the skin temperature is solved against a different shortwave input."
    @param ice_albedo::NF = 0.6 (bounds = 0 .. 1,)

    "[OPTION] Longwave emissivity of the sea-ice tile used in the skin balance; must match the
    longwave scheme's `emissivity_ocean`."
    @param ice_emissivity::NF = 0.98 (bounds = 0 .. 1,)

    "[OPTION] Freezing temperature of sea water [K], the lower boundary for conduction through the ice.
    This is why the scheme needs no ocean model: the ice-ocean interface is at this temperature by
    definition. What a dynamic ocean would add is the basal flux from ocean heat ABOVE freezing, a
    separate and here neglected term."
    @param ocean_freezing_temperature::NF = 271.35 (bounds = Positive,)

    "[OPTION] Melting temperature of the ice and snow SURFACE [K], the upper bound on the skin
    temperature. This is NOT `ocean_freezing_temperature`: that is the seawater freezing point, the
    temperature of the ICE-OCEAN INTERFACE, and it keeps that role as the lower boundary of the
    conduction term above. The surface of ice and snow melts at 273.15 K, 1.8 K higher, and the two
    were the same constant here until 2026-11-26.
    The cap is not a rare branch. Against ERA5's own skin temperature, recovered from its longwave
    pair as sigma*T^4 = rld - rls on the compact pack (concentration above 0.90, 1990-1991), the
    reanalysis is above 271.35 K on 74.2% of northern summer points and 55.8% of southern summer
    points, and this balance is capped on 70.7% and 54.1% of them. Moving the cap to 273.15 takes the
    mean skin bias from -2.86 K to -1.65 K in the northern summer and from -1.66 K to -0.78 K in the
    southern, while both winters are untouched because the cap does not bind there (0.1% and 0.8%).
    The same calibration confirms `skin_conductivity` = 2.4: the northern winter bias is -0.29 K
    there against -3.89 K at the 0.5 a 2 m Arctic column would imply.
    At the cap the surplus is still DISCARDED rather than converted into a melt rate, which is the
    remaining -1.65 K; see docs/dev/2026-11/2026-11-26-ice-skin-surface-melting-point.md."
    @param surface_melting_temperature::NF = 273.15 (bounds = Positive,)

    "[OPTION] Time integration of the flux into the lowermost layer"
    time_integration::FI = DEFAULT_FLUX_INTEGRATION()
end

Adapt.@adapt_structure SurfaceOceanHeatFlux
SurfaceOceanHeatFlux(SG::SpectralGrid; time_integration = DEFAULT_FLUX_INTEGRATION(), kwargs...) =
    SurfaceOceanHeatFlux{SG.NF, typeof(time_integration)}(; time_integration, kwargs...)
initialize!(::SurfaceOceanHeatFlux, ::PrimitiveEquation) = nothing

"""$(TYPEDSIGNATURES)
Sea-ice skin temperature from the zero-heat-capacity surface energy balance, by Newton iteration from
the surface air temperature and capped at the ice/snow surface melting point. See
`SurfaceOceanHeatFlux`'s `sea_ice_skin_temperature` option for the balance and its calibration."""
@inline function sea_ice_skin_temperature(
        heat_flux, atmosphere, rsds, rld, T_air, q_air, pₛ, K_q,
    )
    σ = atmosphere.stefan_boltzmann
    Lₛ = atmosphere.latent_heat_sublimation
    R_vapor = atmosphere.R_vapor
    cₚ = atmosphere.heat_capacity
    Λ = heat_flux.skin_conductivity
    ϵ = heat_flux.ice_emissivity
    T_f = heat_flux.ocean_freezing_temperature          # ice-OCEAN interface, the conduction boundary
    T_melt = heat_flux.surface_melting_temperature      # ice/snow SURFACE, the cap
    K_h = K_q * cₚ
    net_in = (1 - heat_flux.ice_albedo) * rsds + rld            # [W/m²] shortwave absorbed plus longwave down

    T = T_air
    for _ in 1:4
        qₛ = saturation_humidity_ice(T, pₛ, atmosphere)
        f = net_in - ϵ * σ * T^4 + K_h * (T_air - T) + Lₛ * K_q * (q_air - qₛ) + Λ * (T_f - T)
        dq = qₛ * Lₛ / (R_vapor * T^2)                        # Clausius-Clapeyron slope of q_sat,ice
        df = -4 * ϵ * σ * T^3 - K_h - Lₛ * K_q * dq - Λ
        T = T - f / df
    end
    return min(T, T_melt)
end

variables(::SurfaceOceanHeatFlux) = (
    ParameterizationVariable(:sensible_heat_flux, Grid2D(), desc = "Ocean sensible heat flux", units = "W/m^2", namespace = :ocean),
    # solved here (parameterization 11) and READ BY the humidity flux (12, same step) and by the
    # longwave transfer (7, one step behind). That ordering is load bearing; zero until first solved,
    # and every reader falls back to the SST while it is.
    ParameterizationVariable(:sea_ice_skin_temperature, Grid2D(), desc = "Sea ice skin temperature", units = "K", namespace = :ocean),
)

@propagate_inbounds function surface_heat_flux!(ij, vars, heat_flux::SurfaceOceanHeatFlux, model)

    nlayers = model.geometry.nlayers
    cₚ = model.atmosphere.heat_capacity
    ρ = vars.parameterizations.surface_air_density[ij]
    V₀ = vars.parameterizations.surface_wind_speed[ij]
    sea_ice_concentration = haskey(vars.prognostic.ocean, :sea_ice_concentration) ?
        vars.prognostic.ocean.sea_ice_concentration[ij] : zero(ρ)

    ts = time_stepper(model.time_stepping, :ocean)
    SST = get_prognostic_step(vars.prognostic.ocean.sea_surface_temperature, ts, heat_flux)
    T = vars.parameterizations.surface_air_temperature[ij]
    land_fraction = model.land_sea_mask.land_fraction[ij]
    pₛ = vars.parameterizations.surface_pressure[ij]            # surface pressure [Pa]

    # drag coefficient
    d = vars.parameterizations.ocean.boundary_layer_drag_heat[ij]
    drag_ocean = ifelse(heat_flux.use_boundary_layer_drag, d, heat_flux.drag)

    # SPEEDY documentation Eq. 54/56, land/sea fraction included
    # leave out *cₚ here but include below to avoid division
    conductance = ρ * drag_ocean * V₀    # mass conductance [kg/m²/s], = -∂flux/∂T without cₚ
    # the guard this tree keeps against upstream: a NaN sea surface temperature would otherwise
    # reach the atmosphere's tendency and the spectral transform would spread it globally
    flux_water = ifelse(isfinite(SST[ij]), conductance * (SST[ij] - T), zero(eltype(SST)))

    # sea ice insulation: more sea ice ⇒ smaller flux (ℵ / ℵ₀ scaling), or, with sea_ice_tiling,
    # the open-water tile plus conduction through the ice column (see the option for why)
    ℵ₀ = heat_flux.sea_ice_insulation
    if heat_flux.sea_ice_skin_temperature && sea_ice_concentration > 0 && isfinite(SST[ij])
        # solve the ice tile's own skin temperature and let it, not the SST, drive its sensible flux.
        # Shortwave and longwave down are both already set this step.
        q_air = get_prognostic_step(vars.grid.humidity, model.time_stepping, heat_flux)[ij, nlayers]
        T_skin = sea_ice_skin_temperature(heat_flux, model.atmosphere,
                                          vars.parameterizations.surface_shortwave_down[ij],   # top-level in v0.25.0, and before albedo
                                          vars.parameterizations.surface_longwave_down[ij],
                                          T, q_air, pₛ, conductance)
        vars.parameterizations.ocean.sea_ice_skin_temperature[ij] = T_skin
        flux_atmos = (1 - sea_ice_concentration) * flux_water +
                     sea_ice_concentration * conductance * (T_skin - T)
        # the ocean gives up its own tile plus the conduction it feeds into the ice; /cₚ because this
        # variable carries the flux without the heat capacity, which is applied below
        flux_ocean = (1 - sea_ice_concentration) * flux_water +
                     sea_ice_concentration * heat_flux.skin_conductivity *
                     (heat_flux.ocean_freezing_temperature - T_skin) / cₚ
        # both tiles exchange with the air at the full conductance, so the damping sees it undivided
        conductance_atmos = conductance
    else
        insulation = 1 + sea_ice_concentration / ℵ₀
        tile_weight = (1 - sea_ice_concentration) + sea_ice_concentration / (1 + inv(ℵ₀))
        flux_ocean = heat_flux.sea_ice_tiling ? tile_weight * flux_water : flux_water / insulation
        flux_atmos = flux_ocean
        conductance_atmos = heat_flux.sea_ice_tiling ? conductance * tile_weight : conductance / insulation
    end

    # damp explicit flux for stable time integration with thin lowermost layers, applied
    # before storing so that coupled ocean/land receive the flux the atmosphere receives
    damping = surface_flux_damping(heat_flux.time_integration,
                                   (1 - land_fraction) * conductance_atmos, pₛ, model)
    flux_atmos *= damping
    flux_ocean *= damping

    # store without weighting by land fraction for coupling [W/m²] -- what the OCEAN gives up, which
    # with a skin temperature is its own tile plus the conduction into the ice, not what the
    # atmosphere receives
    vars.parameterizations.ocean.sensible_heat_flux[ij] = flux_ocean * cₚ   # to store ocean flux separately too
    flux_atmos *= (1 - land_fraction)                                       # weight by ocean fraction of land-sea mask

    # output/diagnostics: ocean sets the flux (=), land accumulates (+=)
    vars.parameterizations.sensible_heat_flux[ij] = flux_atmos * cₚ        # [W/m²]

    # accumulate with += into end=lowermost layer total flux
    dTdt = get_tendency_step(vars.tendencies.grid.temperature, model.time_stepping, heat_flux)
    dTdt[ij, nlayers] += surface_flux_to_tendency(flux_atmos, pₛ, model)
    return nothing
end

export SurfaceLandHeatFlux

"""Surface sensible heat flux parameterization over land. Calculates the 
turbulent exchange of sensible heat between the land surface and the atmosphere
based on soil temperature differences and wind speed. Uses bulk aerodynamic 
formulas with drag coefficients that can account for surface roughness. 
Fields are $(TYPEDFIELDS)"""
@parameterized @kwdef struct SurfaceLandHeatFlux{NF, FI <: AbstractFluxIntegration} <: AbstractSurfaceHeatFlux
    "[OPTION] Use drag coefficient from calculated following model.boundary_layer.drag"
    use_boundary_layer_drag::Bool = true

    "[OPTION] Or fixed drag coefficient for heat fluxes over land"
    @param drag::NF = 1.2e-3 (bounds = Nonnegative,)       # for neutral stability

    "[OPTION] Snow insulation depth [m], e-folding depth reducing surface heat fluxes"
    @param snow_insulation_depth::NF = 0.05 (bounds = Positive,)

    "[OPTION] Time integration of the flux into the lowermost layer"
    time_integration::FI = DEFAULT_FLUX_INTEGRATION()
end

Adapt.@adapt_structure SurfaceLandHeatFlux
SurfaceLandHeatFlux(SG::SpectralGrid; time_integration = DEFAULT_FLUX_INTEGRATION(), kwargs...) =
    SurfaceLandHeatFlux{SG.NF, typeof(time_integration)}(; time_integration, kwargs...)
initialize!(::SurfaceLandHeatFlux, ::PrimitiveEquation) = nothing

variables(::SurfaceLandHeatFlux) = (
    ParameterizationVariable(:sensible_heat_flux, Grid2D(), desc = "Land sensible heat flux", units = "W/m^2", namespace = :land),
)

@propagate_inbounds function surface_heat_flux!(ij, vars, heat_flux::SurfaceLandHeatFlux, model)

    surface = model.geometry.nlayers
    cₚ = model.atmosphere.heat_capacity
    pₛ = vars.parameterizations.surface_pressure[ij]            # surface pressure [Pa]
    ρ = vars.parameterizations.surface_air_density[ij]
    V₀ = vars.parameterizations.surface_wind_speed[ij]

    # TODO actually implement skin temperature?
    soil_temperature = get_prognostic_step(vars.prognostic.land.soil_temperature, time_stepper(model.time_stepping, :land), heat_flux)
    T_skin_land = soil_temperature[ij, 1]                       # uppermost land layer with index 1
    T = vars.parameterizations.surface_air_temperature[ij]
    land_fraction = model.land_sea_mask.land_fraction[ij]
    snow_depth = haskey(vars.prognostic.land, :snow_depth) ?
        get_prognostic_step(vars.prognostic.land.snow_depth, time_stepper(model.time_stepping, :land), heat_flux)[ij] : zero(T)

    # drag coefficient
    d = vars.parameterizations.land.boundary_layer_drag_heat[ij]
    drag_land = ifelse(heat_flux.use_boundary_layer_drag, d, heat_flux.drag)

    # SPEEDY documentation Eq. 54/56, land/sea fraction included
    # leave out *cₚ here but include below to avoid division
    conductance = ρ * drag_land * V₀     # mass conductance [kg/m²/s], = -∂flux/∂T without cₚ
    flux_land = conductance * (T_skin_land - T)

    # snow insulation: deeper snow ⇒ smaller flux (S / S₀ depth scaling)
    insulation = 1 + snow_depth / heat_flux.snow_insulation_depth
    flux_land /= insulation

    # damp explicit flux for stable time integration with thin lowermost layers, applied
    # before storing so that coupled ocean/land receive the flux the atmosphere receives
    conductance /= insulation
    flux_land *= surface_flux_damping(heat_flux.time_integration, land_fraction * conductance, pₛ, model)

    # store without weighting by land fraction for coupling [W/m²]
    vars.parameterizations.land.sensible_heat_flux[ij] = flux_land * cₚ  # store land flux separately too
    flux_land *= land_fraction                  # weight by land fraction of land-sea mask

    # output/diagnose: ocean sets flux (=), land accumulates (+=)
    vars.parameterizations.sensible_heat_flux[ij] += flux_land * cₚ    # [W/m²]

    # accumulate with += into end=lowermost layer total flux
    dTdt = get_tendency_step(vars.tendencies.grid.temperature, model.time_stepping, heat_flux)
    dTdt[ij, surface] += surface_flux_to_tendency(flux_land, pₛ, model)
    return nothing
end

export PrescribedOceanHeatFlux

"""Prescribed surface sensible heat flux over ocean. Reads heat flux values
from external data sources instead of calculating them dynamically. Useful for
coupled model runs where ocean heat fluxes are provided by an ocean model
or for sensitivity experiments with fixed flux patterns."""
struct PrescribedOceanHeatFlux <: AbstractSurfaceHeatFlux end
Adapt.@adapt_structure PrescribedOceanHeatFlux
PrescribedOceanHeatFlux(::SpectralGrid) = PrescribedOceanHeatFlux()
initialize!(::PrescribedOceanHeatFlux, ::PrimitiveEquation) = nothing

variables(::PrescribedOceanHeatFlux) = (
    PrognosticVariable(:sensible_heat_flux, Grid2D(), desc = "Prescribed ocean sensible heat flux", units = "W/m^2", namespace = :ocean),
    ParameterizationVariable(:sensible_heat_flux, Grid2D(), desc = "Ocean sensible heat flux", units = "W/m^2", namespace = :ocean),
)

@propagate_inbounds function surface_heat_flux!(ij, vars, heat_flux::PrescribedOceanHeatFlux, model)
    land_fraction = model.land_sea_mask.land_fraction[ij]
    pₛ = vars.parameterizations.surface_pressure[ij]                    # surface pressure [Pa]
    cₚ = model.atmosphere.heat_capacity
    surface = model.geometry.nlayers

    # read in a prescribed flux
    flux_ocean = vars.prognostic.ocean.sensible_heat_flux[ij]

    # store without weighting by land fraction for coupling
    vars.parameterizations.ocean.sensible_heat_flux[ij] = flux_ocean    # store ocean flux separately too

    flux_ocean *= (1 - land_fraction)             # weight by ocean fraction of land-sea mask

    # output/diagnose: ocean sets flux (=), land accumulates (+=)
    vars.parameterizations.sensible_heat_flux[ij] = flux_ocean

    # accumulate with += into end=lowermost layer total flux
    flux_ocean /= cₚ                            # [W/m²] -> [K/s]
    dTdt = get_tendency_step(vars.tendencies.grid.temperature, model.time_stepping, heat_flux)
    dTdt[ij, surface] += surface_flux_to_tendency(flux_ocean, pₛ, model)
    return nothing
end

export PrescribedLandHeatFlux

"""Prescribed surface sensible heat flux over land. Reads heat flux values
from external data sources instead of calculating them dynamically. Useful for
coupled model runs where land heat fluxes are provided by a land model
or for sensitivity experiments with fixed flux patterns."""
struct PrescribedLandHeatFlux <: AbstractSurfaceHeatFlux end
Adapt.@adapt_structure PrescribedLandHeatFlux
PrescribedLandHeatFlux(::SpectralGrid) = PrescribedLandHeatFlux()
initialize!(::PrescribedLandHeatFlux, ::PrimitiveEquation) = nothing

variables(::PrescribedLandHeatFlux) = (
    PrognosticVariable(:sensible_heat_flux, Grid2D(), desc = "Prescribed land sensible heat flux", units = "W/m^2", namespace = :land),
    ParameterizationVariable(:sensible_heat_flux, Grid2D(), desc = "Land sensible heat flux", units = "W/m^2", namespace = :land),
)

@propagate_inbounds function surface_heat_flux!(ij, vars, heat_flux::PrescribedLandHeatFlux, model)
    land_fraction = model.land_sea_mask.land_fraction[ij]
    pₛ = vars.parameterizations.surface_pressure[ij]    # surface pressure [Pa]
    cₚ = model.atmosphere.heat_capacity
    surface = model.geometry.nlayers                    # indexing top to bottom

    # read in a prescribed flux
    flux_land = vars.prognostic.land.sensible_heat_flux[ij]

    # store without weighting by land fraction for coupling
    vars.parameterizations.land.sensible_heat_flux[ij] = flux_land  # store land flux separately too

    flux_land *= land_fraction                  # weight by land fraction of land-sea mask

    # output/diagnose: ocean sets flux (=), land accumulates (+=)
    vars.parameterizations.sensible_heat_flux[ij] += flux_land

    # accumulate with += into end=lowermost layer total flux
    flux_land /= cₚ                             # [W/m²] -> [K/s]
    dTdt = get_tendency_step(vars.tendencies.grid.temperature, model.time_stepping, heat_flux)
    dTdt[ij, surface] += surface_flux_to_tendency(flux_land, pₛ, model)
    return nothing
end
