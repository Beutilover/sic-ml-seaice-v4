# reseed_ocean_temperature! is what a run calls after replacing the ocean outside the component's
# own initialisation -- a restart handover, in practice. tos_prev_mean is a NETWORK INPUT, so a
# handover that leaves it holding the startup climatology feeds the first cycle an ocean that is no
# longer there. These tests pin the three things that can go wrong: it must actually copy, it must
# touch only the cells the component owns, and it must refuse to run before initialisation.
using Test, SpeedyWeather

@testset "MLSeaIceV4 ocean-temperature re-seed" begin
    base = joinpath(pkgdir(SpeedyWeather), "src", "parameterizations")
    pkg = joinpath(base, "ml_seaice_weights_v4_s64wtghw_unified_mid")
    if !isdir(pkg)
        @info "no exported package; the re-seed tests are skipped"
    else
        spectral_grid = SpectralGrid(truncation = 32, nlayers = 8, Grid = FullGaussianGrid)
        sea_ice = MLSeaIceV4(spectral_grid;
            initial_sic_path = joinpath(base, "ml_seaice_weights", "initial_sic_t31.bin"),
            weights_dir_mid = pkg,
            weights_dir_highsic = joinpath(base, "ml_seaice_weights_v4_s64wtghw_north_high"),
            weights_dir_lowsic = joinpath(base, "ml_seaice_weights_v4_s64wtghw_unified_low"))
        model = PrimitiveWetModel(spectral_grid; sea_ice)
        simulation = initialize!(model)
        vars = simulation.variables

        owned = copy(Array(sea_ice.initialized))
        @test any(owned)                       # the fixture is only meaningful if it owns cells

        # calling it with the field unchanged must be a no-op, which is the invariant that says it
        # reads the same quantity initialize! seeded from
        before = copy(Array(sea_ice.tos_prev_mean))
        n = reseed_ocean_temperature!(sea_ice, vars)
        @test n == count(owned)
        # isequal, not ==: cells the component does not own hold NaN, and NaN == NaN is false
        @test isequal(Array(sea_ice.tos_prev_mean), before)

        # now replace the ocean the way a handover would, and check it follows
        sst = SpeedyWeather.get_step(vars.prognostic.ocean.sea_surface_temperature.data)
        host = Array(sst)
        host .+= 3.5
        copyto!(sst, host)
        reseed_ocean_temperature!(sea_ice, vars)
        got = Array(sea_ice.tos_prev_mean)
        @test all(isapprox.(got[owned], before[owned] .+ 3.5; atol = 1e-4))
        @test isequal(got[.!owned], before[.!owned])   # cells it does not own are left alone

        # a non-finite temperature falls back to the freezing point, as initialisation does
        host[findfirst(owned)] = NaN
        copyto!(sst, host)
        reseed_ocean_temperature!(sea_ice, vars)
        @test Array(sea_ice.tos_prev_mean)[findfirst(owned)] == sea_ice.freezing_temperature

        # and it refuses to run before initialize!
        fresh = MLSeaIceV4(spectral_grid; weights_dir_mid = pkg,
            weights_dir_highsic = joinpath(base, "ml_seaice_weights_v4_s64wtghw_north_high"),
            weights_dir_lowsic = joinpath(base, "ml_seaice_weights_v4_s64wtghw_unified_low"))
        @test_throws ErrorException reseed_ocean_temperature!(fresh, vars)
    end
end
