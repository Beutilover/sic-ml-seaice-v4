# The component's domain is the WHOLE ocean by default.
#
# Until 2026-12-04 `lat_limit` defaulted to 60 and `lat_limit_south` to 55, so the closure ran
# only inside the two caps and the host's own scheme ran equatorward of them -- a seam at 60N
# straight through the Okhotsk, Bering and Labrador winter ice. Every coupled run from 2026-11-21
# on removed the caps with the run script's "alllat" flag; the DEFAULT, i.e. what a plain
# `MLSeaIceV4(spectral_grid)` does, had been left behind. These tests pin the default down so it
# cannot quietly come back, and they pin the property that the default made reachable: the two
# hemispheric domains must stay DISJOINT.
#
# Why disjointness is not automatic at 0: the northern test is `latd >= lat_limit` and the southern
# one `latd <= -lat_limit_south`, and `-0.0 == 0.0` in Float64, so a point at exactly latitude 0
# passes both. `initialize!` has two places where north and south are separate `if` blocks over the
# same array -- the initial-SIC load and the spectral diffusion -- and such a point would be written
# by both. Gaussian grids have no equator ring, FullClenshawGrid does.

# Self-standing: the test files of this component carry their own `using` so that a single file can
# be run on its own, as the README documents, and not only through the host's `runtests.jl`
# (which does the same imports before including them -- a repeated `using` is a no-op).
using SpeedyWeather, Test

@testset "MLSeaIceV4 latitude domain" begin
    @testset "the shipped default is the whole ocean" begin
        spectral_grid = SpectralGrid(truncation=31, nlayers=8)
        sea_ice = MLSeaIceV4(spectral_grid)
        @test sea_ice.lat_limit == 0.0
        @test sea_ice.lat_limit_south == 0.0
        @test sea_ice.enable_south
    end

    # FullClenshawGrid is chosen deliberately: nlat is odd, so one ring sits at exactly latitude 0.
    # SpectralGrid(::AbstractGrid) derives the truncation from the grid, so the grid is positional.
    spectral_grid = SpectralGrid(FullClenshawGrid(24); nlayers=8)
    # get_londlatds, NOT get_latd: the masks are per POINT, while get_latd is one value per RING.
    _, latd = RingGrids.get_londlatds(spectral_grid.grid)
    @test any(iszero, latd)     # otherwise this file is testing nothing it claims to

    "Build and initialize a model, return (is_arctic, is_antarctic, ocean)."
    function ml_v4_domains(spectral_grid; kwargs...)
        # initial_sic_path="": the shipped initial_sic.bin is a T63 global file and its length check
        # would reject this grid. The domain masks are built before and independently of it.
        sea_ice = MLSeaIceV4(spectral_grid; initial_sic_path="", initial_sic_path_south="", kwargs...)
        model = PrimitiveWetModel(spectral_grid; sea_ice)
        simulation = initialize!(model)
        lf = Array(model.land_sea_mask.land_fraction.data)
        return sea_ice.is_arctic, sea_ice.is_antarctic, lf .< 1
    end

    @testset "default: every ocean point belongs to exactly one hemisphere" begin
        north, south, ocean = ml_v4_domains(spectral_grid)
        @test !any(north .& south)              # disjoint
        @test all(ocean .== (north .| south))   # and covering: no ocean point is left to the host
        @test all(latd[i] >= 0 for i in eachindex(north) if north[i])
        @test all(latd[i] <= 0 for i in eachindex(south) if south[i])
        # the equator ring is claimed, and by the north (is_arctic is built first)
        eq = [i for i in eachindex(latd) if iszero(latd[i]) && ocean[i]]
        @test !isempty(eq)
        @test all(north[i] for i in eq)
        @test !any(south[i] for i in eq)
    end

    @testset "a positive limit still confines the closure to the caps" begin
        north, south, ocean = ml_v4_domains(spectral_grid; lat_limit=60.0, lat_limit_south=55.0)
        @test !any(north .& south)
        @test any(north) && any(south)
        @test all(latd[i] >= 60 for i in eachindex(north) if north[i])
        @test all(latd[i] <= -55 for i in eachindex(south) if south[i])
        # the midlatitudes are left to the host, which is what the default no longer does
        @test !any(north[i] || south[i] for i in eachindex(latd) if -55 < latd[i] < 60)
        @test count(north .| south) < count(ocean)
    end
end
