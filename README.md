# Physics-Constrained Machine Learning for Sea-Ice Parameterisation

**A mixture-of-experts, distilled, and physics-constrained neural sea-ice closure for a GCM without a complete prognostic ocean state.**

This repository implements a sea-ice concentration (SIC) parameterisation in PyTorch and a two-file Julia interface for [SpeedyWeather.jl](https://github.com/SpeedyWeather/SpeedyWeather.jl). The deployed mid-SIC student contains **13,574 trainable parameters**. The central challenge is a physically underdetermined closure problem arising from the absence of essential ocean-state variables in the atmospheric GCM.

![Arctic, one-year offline rollout](docs/rollout_2017_north.gif)

![Antarctic, one-year offline rollout](docs/rollout_2017_south.gif)

*Held-out 2017, 1° grid. Left: ERA5 reference; centre: predicted SIC; right: error. Starting from 31 December 2016, the predicted SIC is fed back for an entire year. Atmospheric forcing remains prescribed from ERA5: this is a **closed-loop offline SIC rollout**.*

## Results at a glance

| Held-out year | Arctic correlation | Antarctic correlation | Mean SIC bias (Arctic / Antarctic) |
|---|---:|---:|---:|
| 1992 | 0.965 | 0.958 | +0.012 / +0.023 |
| 1993 | 0.965 | 0.955 | +0.009 / +0.016 |
| 2010 | 0.953 | 0.946 | +0.031 / +0.008 |
| 2017 | 0.962 | 0.954 | +0.024 / +0.015 |

*Area-weighted hemispheric mean SIC bias. Training: 1980–1988; validation: 1989–1990; these four evaluation years are held out. Values come from the saved executed notebook (§13).*

![Held-out seasonal cycles](docs/rollout_seasonal_cycle.png)

The summer minimum remains challenging. These results demonstrate year-long feedback behaviour under observed atmospheric forcing.

## Why this is a difficult closure problem

Sea-ice evolution depends on ocean heat exchange, thermodynamics and transport, yet the target GCM does not expose the ocean variables required to determine the ice tendency uniquely. History, neighbouring-cell information and network capacity help, but cannot restore the missing state. Multiple learned operators can fit the same reanalysis data and still disagree strongly under changed forcing or repeated coupling.

The modelling objective is to constrain the admissible responses of an underdetermined operator, alongside minimising one-step prediction error, to support physically credible extrapolation. This motivates regime-specific architectures, derivative penalties evaluated at real **and synthetic** states, self-distillation for missing inputs, and high-concentration equilibrium regularisation.

## Model architecture and distillation

Three SIC regimes are combined by smooth concentration-dependent gates rather than hard switches:

| Regime | Model | Role |
|---|---|---|
| Low SIC | `ChangeGateClassifier` | Sparse change/no-change behaviour near the ice edge |
| Mid SIC | `RelaxationMoEClassifier` | Seasonal tendency and relaxation in the marginal/interior pack |
| High SIC | `RelaxationMoEClassifier` | Near-saturated Arctic ice and equilibrium response |

Low and mid bands are trained on pooled hemispheric data; the high band is Arctic-only. Inputs include SIC and its history, SST (`tos`), shortwave and longwave radiative forcing, wind, near-surface air temperature (`tas`), dew point (`tdps`), seasonality, and local spatial gradient/curvature features. The exact feature contract is defined in `sic_pipeline_lib.py` and notebook §1–2.

A 128-wide mid-band teacher is trained with input masking/self-distillation, followed by teacher–student distillation into a compact deployable model. **The documented offline results use `MASK_DISTILL = True`.** Distillation improves tolerance to missing or biased thermodynamic inputs under the tested conditions.

## Physics-constrained loss design

The objective combines weighted SIC-tendency regression and change/sign classification with **soft constraints on derivatives of the learned operator**. These constraints are designed to restrict physically implausible response directions, including away from the observed data manifold.

### Radiative-response monotonicity

One-sided autograd penalties discourage an ice-growth tendency that increases with stronger relevant radiative forcing (`rsds`, `rld`). The derivatives are evaluated on observed samples **and on synthetically perturbed radiative inputs**. Synthetic perturbations probe local forcing directions that may be poorly covered by ERA5 and make the model less reliant on observational correlations alone.

### Coherent atmospheric warming

A directional-derivative penalty discourages the predicted ice-growth tendency from increasing when `tas` and `tdps` rise **together**. The direction uses the feature normalisation so that the derivative corresponds to coherent physical warming, not an arbitrary change in two normalised columns. Synthetic coherent warming perturbations are used to target poorly sampled thermodynamic states, particularly dense ice under atypically cold air. Constraining only `tas` independently can miss a compensating response through `tdps`.

### Geometry-aware spatial-curvature response

A selective, one-sided penalty discourages the learned tendency from **amplifying local SIC extrema** through its curvature feature. The gradient/curvature relation identifies the relevant extremum configurations; it is not blanket diffusion across every strong ice edge. Additional synthetic curvature states probe grid-scale structures rarely present in the training distribution but potentially generated by autoregressive evolution.

### High-SIC equilibrium-map contraction

The high-concentration relaxation model is penalised when its equilibrium-map derivative with respect to SIC exceeds the target contraction threshold. The derivative is evaluated at **synthetically sampled SIC concentrations** while retaining the sampled atmospheric forcing. If satisfied globally, the contraction condition would imply uniqueness of the equilibrium under the relevant mathematical assumptions. Notebook §11 reports measured violations of this condition.

### Optional response controls

The loss implementation also supports a wind-response penalty and response-gradient anchoring. These were developed to avoid imposing an unsupported pointwise wind sign or unintentionally flattening other forcing sensitivities when modifying one response channel. They are configurable experimental terms.

### Why synthetic points matter

The synthetic samples are more than generic data augmentation: they test **the direction of the operator's response** where observational supervision is weak. This helps restrict the effective null space of admissible closures. The executed notebook (§11) distinguishes desired inequalities from measured violation rates and input sensitivities.

## Geometric feature and deployment consistency

The latitude-weighted SIC curvature feature is constructed as follows:

```text
q = ((W - C) + (E - C))/2 + cos^2(lat) * ((N - C) + (S - C))/2
```

`curvature_laplacian`, `curvature_tanh_scale`, and `cross_ref_deg` define the fitted input representation and must remain consistent with the exported weights. The blend gates are likewise tied to the weight set. Notebook §2 checks training constants, cache metadata, exported metadata when present, and Julia defaults. The Julia code uses **fixed angular differences**, not spectral gradients; preserve this convention when changing grid resolution.

## Code and evaluation

- `SIC_v4_s64wtghw_selfcontained_executed.ipynb`: saved training/evaluation outputs, figures and physical diagnostics (recommended for reading).
- `SIC_v4_s64wtghw_selfcontained.ipynb`: editable pipeline with expensive stages disabled by default.
- `sic_pipeline_lib.py`: features, model classes, losses and datasets.
- `build_cache_v2.py`, `processthedata_updated.py`, `add_tdps_to_processed.py`: ERA5 processing and caches.
- `rollout_sweep_dev/`: additional offline rollout and forced-column experiments.
- `make_initial_sic.jl`: prepares the gridded SIC history for the online component.
- `SpeedyWeather.jl-main/SpeedyWeather/src/parameterizations/ml_seaice_v4.jl` and `ml_seaice_model_v4.jl`: the two Julia component files; **both are required**.
- `docs/`: figures and GIFs embedded above.

The repository includes source and saved diagnostics but not ERA5 raw files, training caches, exported weights or complete coupled simulation output. Reproducing a fresh training run requires obtaining ERA5 and enabling the relevant notebook stages.

## Getting the data

The notebook reads `processed/processed_YYYY.nc`: one file per year, `time x latitude x
longitude` = 365/366 x 181 x 360 on a 1° global grid, carrying
`rsds, rls, tos, siconc, tas, tdps, rld, lsm, sfcWind`.

To rebuild it, download the ERA5 daily-mean fields through the
[CDS API](https://cds.climate.copernicus.eu/how-to-api) at `grid: 1.0/1.0` into one folder
per variable, then run `processthedata_updated.py`. The folder-to-variable mapping it
expects is at the top of that file:

```
Downward_SW_rsds -> rsds      2m_tem_tas   -> tas      Downward_LW_rlds -> rld
Net_downard_LW_rls -> rls     10m_windu_uas -> uas      LSM -> lsm (static)
SST_tos -> tos                10m_windv_vas -> vas
SIC_siconc -> siconc          2m_dp_tdps   -> tdps
```

Two conventions that file handles and that are easy to get wrong by hand: the dew-point
source files are latitude-descending while everything else ascends (`standardize_dataset`
fixes latitude order for all variables, not just that one), and `rsds` and `rld` arrive as
hourly accumulations and need the x24 correction.

## Running it

Install `requirements.txt`, then work down the notebook in order. All computationally expensive stages are controlled by flags that default to `False`, so the editable notebook can be run from top to bottom without triggering training or cache generation.

The executed copy is intended for reading; the editable copy is intended for running.

1. **§1 Configuration** — paths, blending gates, and feature-column definitions.
2. **§2 Consistency check** — the four-way agreement described above.
3. **§3 `BUILD_CACHE = True`** — builds the training caches from `processed/`. This step may take several hours.
4. **§5-§8 `TRAIN_MID_TEACHER`, `TRAIN_MID`, `TRAIN_LOW`, `TRAIN_HIGH`** — the four
   networks. The mid band is two stages: a 128-wide self-distilled teacher, then the
   distillation down to the shipped width under the warming penalty.
5. **§9 `RUN_EXPORT = True`** — writes the plain-text weight package next to
   `ml_seaice_v4.jl`, including the `curvature.txt` that §2 reads back. Weights are stored
   as plain `.bin` arrays plus a manifest, so the Julia side needs no Python at run time.
6. **§10-§12** — the offline battery: the blended three-band prediction, the ice edge where
   the low band's change gate lives, per-band scores against the three constraints, and the
   invariants. These print tables.
7. **§13** — the test set: eight one-year **free rollouts**, four years in each hemisphere,
   each seeded only from 31 December of the previous year and then stepped forward on
   reanalysis forcing with its own output as the next input. Two years sit in the training
   distribution and two are decades later. About 50 seconds for all eight.
8. **§14** — the rollouts as figures: the area-weighted mean concentration through the year
   against ERA5, the field from above the pole at the summer minimum, where the error sits
   on the map, and the whole year as an mp4 (GIF if ffmpeg is missing). Ice is shown in white.
9. **§15** — the single-step diagnostics as figures, drawn from the arrays §10-§11 already
   built.

Everything from §13 on displays inline and is written to `report_figures/`.

**On a fresh clone, §2 marks six rows `--` and ends with `CONSISTENT so far`.** The caches
come from §3 and the exported packages from §9, so on a fresh clone they are not written
yet; that is the normal state and it is not a mismatch. What must be `ok` on a fresh clone
is the twelve gate and column rows that §2 compares against `ml_seaice_v4.jl`. A `BAD` row
means a real disagreement.

Run All on a fresh clone finishes with no errors: each stage that is switched off, and each
evaluation section that has no checkpoints to evaluate, prints what it needs and the
notebook carries on.

`MASK_DISTILL` in §1 is set to `True`. Its mid band masks over the teacher's column set
during distillation and matches the teacher under masking, which makes it far more robust to
a missing `tas` or `tdps` input (hide-tas 2.6850 -> 0.8761, hide-tdps 1.6925 -> 0.2764) at a
cost of 0.0106 single-step pooled correlation and 0.0045 on the southern test set. The `False` option refers to a different, previously tested weight family.

**This leaves the exported directory names alone, so the Julia side needs no argument.** A different
mid band is the same package under this naming, so with `MASK_DISTILL = True` §9 writes

```
ml_seaice_weights_v4_s64wtghw_unified_low
ml_seaice_weights_v4_s64wtghw_unified_mid
ml_seaice_weights_v4_s64wtghw_north_high
```

and `ml_seaice_v4.jl`'s own defaults are those same three directories, which this repository
ships no weights for until §9 writes them. Construct the component with the
three directories spelled out only if you renamed them:

```julia
MLSeaIceV4(spectral_grid;
           weights_dir_lowsic  = joinpath(dir, "ml_seaice_weights_v4_s64wtghw_unified_low"),
           weights_dir_mid     = joinpath(dir, "ml_seaice_weights_v4_s64wtghw_unified_mid"),
           weights_dir_highsic = joinpath(dir, "ml_seaice_weights_v4_s64wtghw_north_high"))
```

§2 prints exactly these three lines, marked `ok`, for the same reason: the name is
deliberately one of the file's defaults. With `MASK_DISTILL = False` the names still match the
defaults and nothing has to be passed.


## The offline test battery

Beyond the notebook's own §10-§12, `rollout_sweep_dev/` holds the diagnostics the model was
judged on:

- `central_pack_rollout.py` — multi-month free rollout of the blended three-band model
- `test_set_eval.py` — the held-out test years, north and south
- `box_forced_cycle.py`, `box_emulation*.py` — a single-column forced seasonal cycle, which
  isolates the parameterisation from circulation feedbacks
- `box_cycle_multicell.py` — the same idea with the neighbour columns switched on. Those
  single-column files are zero-dimensional by construction: a uniform cell under uniform
  forcing stays uniform, so the gradient and curvature columns sit at exactly zero for the
  whole integration. Here a small biperiodic box is driven by a forcing that varies in space
  and is held fixed in time, which no uniform state can be a fixed point of, so the columns
  stay live. A year of melt forcing and a year of freeze forcing are run in both orders, and
  every configuration is repeated with the three columns zeroed as the control. The two years
  are exact mirrors about a centre forcing, and the box is spun up under that centre forcing
  first, so the state they start from is its equilibrium rather than a number chosen for them
  — without that, two amplitudes can come out equal while the response is strongly asymmetric
- `box_cycle_asymmetry.py` — the melt/freeze asymmetry of the box above, in amplitude, in
  rate, and at the first step before any feedback through the state has acted. It checks the
  mirror and the start it is measured from rather than assuming either
- `box_response_curve.py` — the equilibrium concentration as a function of a uniform forcing:
  an independent measurement of the same asymmetry, the place the spin-up's end state can be
  read off, a check of every point on the segment from both an ice-free and an ice-covered
  start for bistability, and a comparison of the box's two equilibria against what the curve
  predicts for them
- `box_cycle_energy_symmetry.py` — whether that construction, which is exact in the mixing
  weight, is also symmetric in the surface energy budget. It is not quite, and the factor is
  reported rather than assumed away
- `plot_box_cycle_paper.py`, `plot_box_cycle_multicell.py`, `plot_box_response_curve.py` — the figures for the two
- `rollout_lib.py`, `_eval_rows*.py` — the shared loading and scoring code

These scripts resolve the repository root from their own location (override with
`SIC_ROOT`) and write their output into `report_figures/`. `box_forced_cycle.py` picks its
weight set from the `WSET` environment variable; set `WSET=lapmtasmd` to run it against what
this notebook builds. The suffixes the shared modules load at import time come from
`SIC_BOX_SUFFIX_LOW` / `_HIGH` / `_MID`, which §10 sets for you; the defaults are the older
weight family and point at a cache this repository does not build.

The anti-bistability requirement is not tested by a script here: it is a training constraint in
the high band's training objective (the global contraction bound, §8), and §11 of the
notebook checks it on held-out data directly. A separate equilibrium sweep over an
Arctic forcing climatology was used during development; it is left out of this
repository because the climatology it consumed was not reproducible from anything
here, and the notebook reports the measured behaviour of the soft constraint.


## The online component

`ml_seaice_v4.jl` is a SpeedyWeather.jl sea-ice parameterisation; it `include`s
`ml_seaice_model_v4.jl`, which holds the weight loader, the feature normalisation and the
forward passes, so the two files are the component. It loads the three weight
packages from directories beside itself, forms the gradient and curvature columns from the
model's own grid, blends the three bands through the SIC gate, and applies the tendency.

Note that the gradient and curvature columns are formed with **fixed angular differencing**,
not spectrally: 2°-trained weights transfer to a 1° grid unchanged, so no spectral gradient
is needed, but the angular baseline has to be fixed rather than grid-relative.

### Running it in SpeedyWeather

The component consists of three source files. To use it you need a SpeedyWeather source
checkout whose API it matches (it was written against 0.25.0), with the three files in
`SpeedyWeather/src/parameterizations/` and one line added to `SpeedyWeather/src/SpeedyWeather.jl`:

```julia
include("parameterizations/ml_seaice_v4.jl")     # it includes the other two itself
```

`export MLSeaIceV4` is inside the component, so nothing else has to be registered.

Then build the initial sea-ice state. The ML update runs once every five days and the networks
take the three previous cycles' concentrations as inputs, so the initial condition is four
fields five days apart, on the model's own grid, in one file:

```
julia --project=/path/to/SpeedyWeather make_initial_sic.jl \
      --trunc 63 --start 1989-01-01 --processed processed --out /path/to/weights_dir
```

The initial-state file supplies the four SIC history fields required for a reanalysis-initialised run. If the file is absent, the component starts from the atmospheric model's initial concentration and fills the history slots from that state, producing a flat-history cold start in both hemispheres.

With the file and the exported weights:

```julia
spectral_grid = SpectralGrid(trunc=63, nlayers=8, Grid=FullGaussianGrid)
sea_ice = MLSeaIceV4(spectral_grid;
    weights_dir_lowsic  = joinpath(dir, "ml_seaice_weights_v4_s64wtghw_unified_low"),
    weights_dir_mid     = joinpath(dir, "ml_seaice_weights_v4_s64wtghw_unified_mid"),
    weights_dir_highsic = joinpath(dir, "ml_seaice_weights_v4_s64wtghw_north_high"),
    initial_sic_path       = joinpath(dir, "initial_sic_t63_19890101.bin"),
    initial_sic_path_south = joinpath(dir, "initial_sic_t63_19890101.bin"))
model = PrimitiveWetModel(spectral_grid; sea_ice=sea_ice)
simulation = initialize!(model)
run!(simulation, period=Day(30))
```

One file serves both hemispheres: the blocks are global fields and the component masks each to
its own domain.


### GCM integration

The learned sea-ice parameterisation is integrated into [SpeedyWeather.jl](https://github.com/SpeedyWeather/SpeedyWeather.jl), supporting T31, T63, and T127 configurations on both CPU and GPU architectures. The implementation automatically follows the architecture of the surrounding model, selecting either the original serial update or a GPU-compatible parallel sweep. Model fields remain resident on the GPU throughout the sea-ice update, avoiding unnecessary host–device transfers.

The repository includes the Julia implementation, model-weight export pipeline, GPU compatibility patches, and dedicated numerical verification tests.

#### GPU acceleration

GPU execution is enabled directly through SpeedyWeather's architecture interface:

```julia
spectral_grid = SpectralGrid(
    trunc=127,
    nlayers=15,
    Grid=FullGaussianGrid,
    architecture=SpeedyWeather.GPU()
)

sea_ice = MLSeaIceV4(spectral_grid; ...)
```

Benchmarks were performed on a single NVIDIA L40 GPU at T127 resolution over 12 simulated days (3,457 time steps), comparing CPU and GPU execution of the same model configuration.

| Performance metric | CPU | GPU | Speedup |
|---|---:|---:|---:|
| Full GCM wall-clock time | 2,500 s | 164 s | **15.2×** |
| Sea-ice update per step | 1.67 ms | 0.30 ms | **5.6×** |

The GPU implementation preserves the acceleration of the full coupled model while incorporating the learned sea-ice parameterisation. Performance benefits increase with resolution; at T63, GPU kernel-launch overhead can outweigh the computational savings of the parallel sea-ice update itself.

A **three-year coupled T127 simulation** has completed successfully.

#### Numerical verification

The implementation includes dedicated tests for numerical consistency and long-term integration:

- **Serial/parallel consistency:** Bit-for-bit agreement between serial and parallel sweeps on CPU.
- **CPU/GPU agreement:** At T31, the maximum absolute difference is `5.4e-7`, with 4,317 of 4,608 grid points matching exactly.
- **Long-term stability:** Successful three-year coupled integration at T127.
- **Reproducibility:** GPU run-to-run variability has been independently isolated to the underlying SpeedyWeather/CUDA execution path using tests without the sea-ice component. CPU execution provides a deterministic regression reference.

#### Implementation and compatibility

The GPU integration includes targeted compatibility patches to SpeedyWeather and SpeedyTransforms, addressing implicit `Float64` promotion in `Float32` calculations. An additional cloud parameterisation option, `cloud_top_from_maximum` (default `false`), restores the original SPEEDY convention of selecting cloud cover and cloud-top height from the same moistest eligible layer.

The implementation has been validated with **Julia 1.12.7** and supports single-GPU execution. Independent simulations can be distributed across multiple devices using separate processes and `CUDA_VISIBLE_DEVICES`.

GPU integrations currently run without checkpointing. Within the ML sea-ice component, `apply_spectral_diffusion` is supported on the serial path; enabling it with the GPU parallel sweep raises an explicit initialisation error.

#### Starting from a restart

`MLSeaIceV4` names the seawater freezing point `freezing_temperature`, which is the name SpeedyWeather's `SlabOcean` looks for when it caps the initial sea surface temperature at the freezing point. Without that spelling the cap is silently skipped and the run begins on the raw monthly climatology, whose polar values are the reanalysis surface where that surface is ice and so lie well below freezing.

If a run replaces the ocean after initialisation — handing it over from a restart, for example — it must tell the component, because the previous-cycle ocean temperature the bands read is a network input and was filled at startup from the ocean that has just been replaced:

```julia
simulation = initialize!(model)
# ...the caller copies a restart's sea surface temperature into simulation.variables...
n = reseed_ocean_temperature!(sea_ice, simulation.variables)   # returns the cells re-seeded
```

Only cells the component owns are touched, and a non-finite temperature falls back to the freezing point exactly as initialisation does. Calling it before `initialize!` is an error rather than a silent no-op.

#### Verification tests

```bash
# Serial/parallel numerical consistency
julia --project=SpeedyWeather SpeedyWeather/test/parameterizations/ml_seaice_v4_kernel_sweep.jl

# GPU execution and numerical verification
julia --project=SpeedyWeather SpeedyWeather/test/GPU/ml_seaice_v4_kernel.jl
```

The CPU test verifies bit-for-bit agreement between the serial and parallel implementations, independently of stored reference values.


