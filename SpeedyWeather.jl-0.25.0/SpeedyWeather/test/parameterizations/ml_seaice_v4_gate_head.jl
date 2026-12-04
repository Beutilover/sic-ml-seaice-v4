# The two forward passes of the v4 sea-ice component must agree.
#
# There are two implementations of the same network: `ml_forward_v4` /
# `ml_forward_changegate_with_prob` (scalar, taken by every plain CPU run) and
# `ml_forward_flat_v4` / `ml_forward_flat_changegate_v4` (allocation-free, taken only when
# the run is flat/kernel/metal/GPU). On 2026-11-21 the learned gate unit of the low band was
# added to the flat pass and not to the scalar one, so for the following days every CPU
# coupled run of a gate-head package ran the low band with no gate at all - the external
# threshold is refused by initialize! precisely because "the gate is inside the band", and
# the gate inside the band was never reached. The gap was up to 0.906 in five-day tendency.
#
# This test therefore does not check one feature. It sweeps every weights package on disk and
# asserts the two passes agree, so that anything added to one pass and not the other fails
# here instead of in a three-hour coupled run.

# Self-standing: the test files of this component carry their own `using` so that a single file can
# be run on its own, as the README documents, and not only through the host's `runtests.jl`
# (which does the same imports before including them -- a repeated `using` is a no-op).
using SpeedyWeather, Test

using Random

const ML_V4_WEIGHTS_ROOT = joinpath(dirname(pathof(SpeedyWeather)), "parameterizations")
const ML_V4_PATH_TOL = 1.0f-5
const ML_V4_NSAMPLES = 40

"Random inputs through both passes; returns the worst absolute disagreement."
function ml_v4_path_gap(dir, changegate::Bool)
    w = changegate ? SpeedyWeather.load_ml_weights_changegate_v4(dir) :
        SpeedyWeather.load_ml_weights_v4(dir)
    fw = SpeedyWeather.flatten_weights_v4(w)
    nx = size(fw.W1, 1); H = size(fw.W1, 2); Mm = size(fw.Wm, 2)
    xb = zeros(Float32, nx, 1); h1 = zeros(Float32, H, 1)
    h2 = zeros(Float32, H, 1); mb = zeros(Float32, Mm, 1)
    gap = 0.0f0
    for t in 1:ML_V4_NSAMPLES
        rng = MersenneTwister(991 + t)
        x = Float32.(randn(rng, nx))
        sic = Float32(rand(rng))
        hist3 = (Float32(rand(rng)), Float32(rand(rng)), Float32(rand(rng)))
        xb[:, 1] .= x
        if changegate
            tendency_flat, p_flat = SpeedyWeather.ml_forward_flat_changegate_v4(
                fw, xb, h1, h2, mb, 1, sic, hist3)
            tendency_scalar, p_scalar = SpeedyWeather.ml_forward_changegate_with_prob(
                w, collect(x), sic, hist3)
            gap = max(gap, abs(tendency_flat - tendency_scalar), abs(p_flat - p_scalar))
        else
            tendency_flat = SpeedyWeather.ml_forward_flat_v4(fw, xb, h1, h2, mb, 1, sic, hist3)
            tendency_scalar = SpeedyWeather.ml_forward_v4(w, collect(x), sic, hist3)
            gap = max(gap, abs(first(tendency_flat) - first(tendency_scalar)))
        end
    end
    return w, gap
end

@testset "ML sea ice v4: the two forward passes agree" begin
    packages = sort(filter(d -> startswith(d, "ml_seaice_weights_v4_") &&
                                isdir(joinpath(ML_V4_WEIGHTS_ROOT, d)),
                           readdir(ML_V4_WEIGHTS_ROOT)))
    @test !isempty(packages)

    # The low band carries the change gate; the mid and high bands are plain regressors.
    nchecked, ngatehead = 0, 0
    for package in packages
        dir = joinpath(ML_V4_WEIGHTS_ROOT, package)
        changegate = endswith(package, "_low")
        w, gap = ml_v4_path_gap(dir, changegate)
        @test gap < ML_V4_PATH_TOL
        gap < ML_V4_PATH_TOL || @info "forward passes disagree" package gap
        nchecked += 1
        changegate && w.has_gate_head && (ngatehead += 1)
    end

    # The regression is only covered if at least one package actually declares a gate unit;
    # a tree with none would pass vacuously.
    @test ngatehead > 0
    @info "checked both forward passes" nchecked ngatehead
end
