# The ice-surface energy balance of `SurfaceOceanHeatFlux.sea_ice_skin_temperature`, and in
# particular its cap. Until 2026-11-26 the cap used `ocean_freezing_temperature` -- the SEAWATER
# freezing point, which is the ice-OCEAN interface and the lower boundary of the conduction term --
# where the melting point of the ice and snow SURFACE belongs. The two are 1.8 K apart and ERA5 is
# above the lower one on most of the summer pack, so the cap was binding in the wrong place.

# Self-standing: the test files of this component carry their own `using` so that a single file can
# be run on its own, as the README documents, and not only through the host's `runtests.jl`
# (which does the same imports before including them -- a repeated `using` is a no-op).
using SpeedyWeather, Test

@testset "Sea ice skin temperature" begin
    spectral_grid = SpectralGrid(truncation = 32, nlayers = 8)
    model = PrimitiveWetModel(spectral_grid)
    atmosphere = model.atmosphere
    NF = spectral_grid.NF

    heat_flux = SurfaceOceanHeatFlux(spectral_grid, sea_ice_skin_temperature = true)
    T_melt = heat_flux.surface_melting_temperature
    T_f = heat_flux.ocean_freezing_temperature

    # the two constants are distinct and in the right order
    @test T_melt > T_f
    @test T_melt ≈ 273.15
    @test T_f ≈ 271.35

    pₛ = NF(1e5)
    K_q = NF(1e-2)            # mass conductance [kg/m²/s]
    skin(rsds, rld, T_air, q_air; hf = heat_flux) =
        SpeedyWeather.sea_ice_skin_temperature(hf, atmosphere, NF(rsds), NF(rld), NF(T_air),
                                               NF(q_air), pₛ, K_q)

    # polar night: no shortwave, weak longwave down, cold air. The balance is far from the cap, so
    # the two constants cannot be distinguished -- and the solution sits between the air and the
    # conduction boundary, which is what a conducting skin does.
    T_winter = skin(0, 160, 240, 1e-4)
    @test 240 < T_winter < T_f
    heat_flux_old = SurfaceOceanHeatFlux(spectral_grid, sea_ice_skin_temperature = true,
                                         surface_melting_temperature = T_f)
    @test skin(0, 160, 240, 1e-4; hf = heat_flux_old) ≈ T_winter

    # melting season: a surplus of absorbed radiation saturates the balance and the cap binds
    T_summer = skin(400, 300, 275, 3e-3)
    @test T_summer ≈ T_melt
    # with the pre-2026-11-26 constant the same forcing is capped 1.8 K lower, which is the defect
    @test skin(400, 300, 275, 3e-3; hf = heat_flux_old) ≈ T_f

    # the cap is an upper bound everywhere, over a wide sweep of forcings
    for rsds in (0, 100, 300, 600), rld in (120, 200, 280), T_air in (230, 250, 270, 280)
        T = skin(rsds, rld, T_air, 1e-3)
        @test T <= T_melt
        @test isfinite(T)
    end
end
