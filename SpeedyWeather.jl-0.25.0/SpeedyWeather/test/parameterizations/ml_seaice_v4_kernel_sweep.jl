# The kernel sweep must be the SAME computation as the serial one, not merely a close one: it runs
# in production in place of it. Checked here on the CPU backend (so no GPU is needed) through a real
# coupled run, because that is the only way the carried state -- the history, the previous tos and
# the initialised flags -- gets exercised across more than one update.
using SpeedyWeather, Test, Dates

const SEAICE_WEIGHTS = joinpath(@__DIR__, "..", "..", "src", "parameterizations")
const SEAICE_SET = "ml_seaice_weights_v4_s64wtghw"   # the shipped package

seaice_weights_available() =
    isdir(joinpath(SEAICE_WEIGHTS, "$(SEAICE_SET)_unified_mid")) &&
    isfile(joinpath(SEAICE_WEIGHTS, "ml_seaice_weights", "initial_sic_t31.bin"))

function build_seaice_sim(; kwargs...)
    spectral_grid = SpectralGrid(truncation = 32, nlayers = 15, Grid = FullGaussianGrid,
                                 architecture = SpeedyWeather.CPU())
    sea_ice = MLSeaIceV4(spectral_grid;
        initial_sic_path = joinpath(SEAICE_WEIGHTS, "ml_seaice_weights", "initial_sic_t31.bin"),
        initial_sic_path_south = joinpath(SEAICE_WEIGHTS, "ml_seaice_weights", "initial_sic_t31.bin"),
        weights_dir_mid = joinpath(SEAICE_WEIGHTS, "$(SEAICE_SET)_unified_mid"),
        weights_dir_highsic = joinpath(SEAICE_WEIGHTS, "$(SEAICE_SET)_north_high"),
        weights_dir_lowsic = joinpath(SEAICE_WEIGHTS, "$(SEAICE_SET)_unified_low"),
        curvature_tanh_scale = 0.5, curvature_laplacian = true,
        tos_ceiling_from_training = 1.0, kwargs...)
    model = PrimitiveWetModel(spectral_grid; sea_ice = sea_ice)
    simulation = initialize!(model)
    start = DateTime(1989, 1, 1)
    simulation.variables.prognostic.clock.time = start
    simulation.variables.prognostic.clock.start = start
    sea_ice.last_update[] = start
    return simulation, sea_ice
end

if !seaice_weights_available()
    @info "MLSeaIceV4 kernel sweep: weight package $(SEAICE_SET) not present, skipping"
else
    @testset "MLSeaIceV4 kernel_sweep preconditions" begin
        # all three are refused rather than silently switched on, because each one is a statement
        # about what makes the parallel form legal or meaningful
        @test_throws ErrorException build_seaice_sim(kernel_sweep = true, cross_from_snapshot = true)
        # [2026-11-13] cross_from_snapshot is now unconditional and refused when false for ANY
        # model, parallel or not, so this asks for the sequential sweep explicitly and must fail.
        @test_throws ErrorException build_seaice_sim(kernel_sweep = true, flat_forward = true,
                                                    cross_from_snapshot = false)
        @test_throws ErrorException build_seaice_sim(kernel_sweep = true, flat_forward = true,
                                                    cross_from_snapshot = true,
                                                    cross_snapshot_report = 2)
    end

    # [2026-11-11] The two paths are BIT-IDENTICAL in an ordinary build -- verified on a real
    # coupled T31 run over one, two and three 5-day updates, on the prognostic fields and on the
    # carried state. They are not bit-identical under `--check-bounds=yes`, and that is a property
    # of the FLAG rather than of this component: measured at one update, the serial path compared
    # against ITSELF across the two build modes gives a global sea-ice sum of 666.8807758484124
    # with the flag against 666.8807756109252 without it. Forcing bounds checks suppresses
    # vectorisation, which changes a reduction order, and the serial loop and the kernel are two
    # inlining contexts of the same arithmetic that the compiler then treats differently (kernel
    # under the flag: 666.8807761166333). Every one of those numbers is reproducible run to run, so
    # the test demands exactness where exactness is meaningful and a tight bound otherwise.
    const EXACT = Base.JLOptions().check_bounds != 1

    same(a, b; atol) = EXACT ? isequal(a, b) : all(isapprox.(a, b; atol = atol, nans = true))

    # [2026-12-04] A RELATIVE bound for the fields whose MAGNITUDE is set by the tropics. The
    # component's domain is now the whole ocean rather than two polar caps, so `sst` and
    # `tos_prev_mean` carry values near 300 K and not only near 271 K, and the accumulators carry
    # tropical insolation rather than polar -- an absolute 1e-2 bound written for the polar case is
    # some 320 Float32 eps at 300 K and far less than that on a radiation sum of order 1e5.
    # Under --check-bounds=yes the two paths are not bit-identical by construction (the note above),
    # the round-off they differ by is spread globally by the spectral transform within days, and the
    # slab ocean integrates it, so the largest ABSOLUTE disagreement necessarily lands wherever the
    # field is largest. Measured worst case over the whole ocean at one update: 0.0114 K at
    # 299.73 K, i.e. 3.8e-5 relative, at 9.3N with sic = 0. In an ordinary build the two paths stay
    # BIT-IDENTICAL over that same whole-ocean domain (max|dsst| = 0 measured) -- that is what
    # certifies the kernel, and EXACT still demands it, so loosening only the inexact branch gives
    # up nothing that was being tested. The 1e-6 absolute floor is there for the points where both
    # paths hold an exact zero (an accumulator in polar night), which a pure rtol would reject if
    # one of them were a single ulp off it.
    same_rel(a, b; rtol) =
        EXACT ? isequal(a, b) : all(isapprox.(a, b; rtol = rtol, atol = 1.0e-6, nans = true))

    @testset "MLSeaIceV4 kernel_sweep matches the serial sweep" begin
        both = (flat_forward = true, cross_from_snapshot = true)
        results = map((false, true)) do kernel
            simulation, sea_ice = build_seaice_sim(; both..., kernel_sweep = kernel)
            run!(simulation, period = Day(6))      # one 5-day update, at day 5
            ocean = simulation.variables.prognostic.ocean
            return (sic = copy(Array(ocean.sea_ice_concentration)),
                    sst = copy(Array(ocean.sea_surface_temperature)),
                    hist1 = copy(sea_ice.sic_hist1), hist2 = copy(sea_ice.sic_hist2),
                    hist3 = copy(sea_ice.sic_hist3), tos = copy(sea_ice.tos_prev_mean),
                    initialized = copy(sea_ice.initialized))
        end
        serial, kernel = results

        # the update has to have done something, or the comparison below is vacuous
        @test count(serial.initialized) > 0
        @test any(isfinite, serial.tos)
        @test any(>(0.15f0), serial.sic)

        @test same(serial.sic, kernel.sic; atol = 1.0e-5)
        @test same_rel(serial.sst, kernel.sst; rtol = 1.0e-4)

        # the carried state, which the kernel path holds on the device and copies back. The run
        # script checkpoints these HOST arrays and restores them on restart, so a stale copy would
        # silently reset the sea-ice history -- a wrong answer with no error.
        @test serial.initialized == kernel.initialized
        for name in (:hist1, :hist2, :hist3)        # concentrations: an absolute bound is right
            a = getfield(serial, name); b = getfield(kernel, name)
            @test isequal(isfinite.(a), isfinite.(b))   # the same points are live on both paths
            @test same(a, b; atol = 1.0e-5)
        end
        # tos_prev_mean is a temperature, and now a tropical one too: relative, as for sst
        @test isequal(isfinite.(serial.tos), isfinite.(kernel.tos))
        @test same_rel(serial.tos, kernel.tos; rtol = 1.0e-4)
    end

    # [2026-11-27] The per-timestep accumulation had no test of its own VALUES anywhere. The GPU
    # file drives the kernel and asserts only that its output is finite and positive, and the
    # testset above reaches the accumulators solely through the sic/sst the 5-day update produces
    # from them -- so an accumulator that was wrong by a constant factor could still pass, since
    # the update is dominated by the band networks rather than by any one channel's magnitude.
    # This compares the accumulators themselves. It is the covering test for removing the
    # synchronize that used to follow the launch, and it runs inside 5 days so that no update has
    # reset them yet.
    @testset "MLSeaIceV4 kernel accumulation matches the serial accumulation" begin
        both = (flat_forward = true, cross_from_snapshot = true)
        results = map((false, true)) do kernel
            simulation, sea_ice = build_seaice_sim(; both..., kernel_sweep = kernel)
            run!(simulation, period = Day(2))          # short of the first update
            B = sea_ice.kernel_buffers
            host = (rsds = :accum_rsds, lw = :accum_lw, wind = :accum_wind,
                    tas = :accum_tas, tos = :accum_tos, tdps = :accum_tdps)
            dev = (rsds = :acc_rsds, lw = :acc_lw, wind = :acc_wind,
                   tas = :acc_tas, tos = :acc_tos, tdps = :acc_tdps)
            # on the kernel path the host arrays are never written -- the serial loop is skipped --
            # so the accumulators have to be read from wherever that path keeps them
            acc = NamedTuple(k => (kernel ? copy(Array(getfield(B, dev[k]))) :
                                            copy(getfield(sea_ice, host[k])))
                             for k in keys(host))
            return (acc = acc, count = sea_ice.accum_count,
                    sst = copy(Array(simulation.variables.prognostic.ocean.sea_surface_temperature)),
                    on_device = kernel && B !== nothing && B.resident)
        end
        serial, kernel = results

        # the two paths must really be different paths, or this compares a thing with itself
        @test kernel.on_device
        @test !serial.on_device
        # and something must have accumulated, or every comparison below is vacuous
        @test serial.count > 0
        @test serial.count == kernel.count
        @test any(>(0.0), serial.acc.rsds)

        for k in keys(serial.acc)
            a = serial.acc[k]; b = kernel.acc[k]
            @test isequal(isfinite.(a), isfinite.(b))
            @test same_rel(a, b; rtol = 1.0e-4)
        end
        # the accumulation also WRITES one field: the tos floor is applied in the same loop
        @test same_rel(serial.sst, kernel.sst; rtol = 1.0e-4)
    end
end
