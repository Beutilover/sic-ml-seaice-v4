"""TEMPORAL GENERALISATION in a small biperiodic box with SPATIALLY VARYING forcing.

Every box in this project before this one is zero-dimensional in disguise, and says so.
box_emulation, box_forced_cycle, box_regime_cycles and box_stretched_season all drive a spatially
UNIFORM cell: with a uniform initial condition, uniform forcing and a deterministic model, every
cell of a periodic domain stays equal to every other cell forever, so the three neighbour columns
sit at exactly zero for the whole integration.

A STRUCTURED INITIAL CONDITION DOES NOT FIX THAT, which is the first thing this file measured and
the reason it is written the way it is. Under uniform forcing an imposed ice edge is gone within
about twenty 5-day blocks -- and a control with the neighbour columns forced to zero loses it in
the same twenty, so the structure does not diffuse away, it is pulled away by the single attractor
that uniform forcing has. After that the field is uniform and the neighbour columns are exactly
zero again, so the box has quietly reverted to the 0-D case for the rest of the run.
FORCING_CONTRAST=0 reproduces that behaviour from this file.

What keeps the neighbour columns alive is a forcing that VARIES IN SPACE and is held fixed in
time. Then no uniform state can be a fixed point: the warm part of the box and the cold part are
pulled towards different concentrations, the gradient and curvature columns see that difference at
every step, and whatever balance the box settles into is one the neighbour terms are part of.

HOW THE SPATIAL FORCING IS BUILT, and why not by varying one field. The six forcing fields are not
independent -- warm air comes with more downward longwave, a higher dewpoint and a warmer mixed
layer -- so varying tas alone would hand the model combinations that do not occur. Each cell is
instead given a CONVEX COMBINATION of the two observed climatological states, p = 0 the cold one
and p = 1 the warm one, with p varying across the box and fixed in time. Every cell's forcing is
therefore a point on the segment between two means of real data, and the fields co-vary the way
they do in the data. The two endpoints are the mean of the coldest and the warmest 5 per cent of
the northern training population by air temperature, which is box_forced_cycle.py's construction.

  melt year    p = CENTER + EXCURSION * (1 - CONTRAST * u),   u in [0,1] across the box
  freeze year  p = CENTER - EXCURSION * (1 - CONTRAST * u)

so p_melt + p_freeze = 2 * CENTER in every cell: the two years are exact reflections of each other
about one forcing, in all six fields at once, and the spatial pattern is the same shape in both.

THE START IS SPUN UP, AND THAT IS THE WHOLE OF THE FIX. [2026-12-09] This file first ran with the
mirror centred on p = 1/2 and the box started from a chosen SIC of 0.5, and reported that the two
branches moved the same distance in opposite directions. That was an artefact of the pairing. The
state the two forcings are reflections about is not a number one picks, it is the EQUILIBRIUM UNDER
THE CENTRE FORCING, and at p = 1/2 that equilibrium is SIC 0.6028 (box_response_curve.py), a tenth
of the scale from the 0.5 the box was started at. Amplitudes measured from a state that is not the
centre of the forcing can come out equal while the response is strongly asymmetric, which is what
happened.

The fix does not require a contrived centre. The box is SPUN UP under the centre forcing itself for
SPINUP_BLOCKS blocks, and that spun-up state -- uniform, since the centre forcing is uniform -- is
what both years start from. Any representative centre then works, because the start is its
equilibrium by construction rather than by coincidence. The default centre is p = 1/2, the midpoint
of the segment between the two observed endpoint climatologies, which is the obvious general
choice. MIRROR_CENTER=equilibrium is also available and solves instead for the p whose equilibrium
is SIC_INIT, which makes the start a round number at the cost of a centre that is not.

The caveat box_forced_cycle.py states applies here too and is not hidden: a deep-winter cold snap
at SIC 0 barely occurs in ERA5, so the corners of this box can sit outside the training support.

BIPERIODICITY. The shipped cross builders roll in longitude but clamp in latitude, so a bare NxN
array would not be periodic meridionally. The box is tiled three times in latitude before the
columns are built and only the middle tile is kept: its rows then see the box's own rows across
the seam, which is what biperiodic means, and the clamped edges fall in the outer tiles where
nothing is read. The operator itself is untouched.

CONTROL. Every configuration is run twice, once normally and once with the three cross columns
forced to zero, and the difference is reported. This is not an ablation of a design choice; it is
the only way to tell what the neighbour columns did from what the forcing did.

ON THE RESIDUAL IN THE PATH TABLE. At the default one year per phase the freeze-ending pair agrees
exactly and the melt-ending pair differs by 2e-05 in the mean and 8e-05 at the worst cell. That is
not a hysteresis loop: re-run at PHASE_BLOCKS=146 and both pairs agree to 0.00000 in the mean and
0.00000 at every cell, so the one-year residual is a melt branch that has not quite finished
converging. Checked 2026-12-09.

Usage: box_cycle_multicell.py [set_name ...]      default: s64wtghw, the shipped two-degree arm
Env:   N=5  PHASE_BLOCKS=73  FORCING_CONTRAST=0.4  LAT=80  GRID=2
       MIRROR_CENTER=0.5|equilibrium   EXCURSION=0.3   SPINUP_BLOCKS=73   SIC_INIT=0.5
       (SIC_INIT seeds the spin-up and, with MIRROR_CENTER=equilibrium, is the target it solves for)
"""
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import rollout_lib as R
import central_pack_rollout as C
import sic_pipeline_lib as L

torch.set_grad_enabled(False)
R.TOS_FILL_WIDTH, R.TOS_FILL_CENTER = 0.0, 0.30   # the whole s64 lineage runs with no tos bound

SETS = sys.argv[1:] or ["s64wtghw"]
N = int(os.environ.get("N", 5))                   # an N x N biperiodic box
GRID = int(os.environ.get("GRID", 2))             # the arm's HOME grid; 1 is the served grid
LAT = float(os.environ.get("LAT", 80.0))
PHASE_BLOCKS = int(os.environ.get("PHASE_BLOCKS", 73))        # one year of 5-day blocks per phase
# [2026-12-09] 0.4 and not more. The contrast sets how far each cell's forcing sits from the
# midpoint, so a larger one gives a stronger spatial signal -- but at 0.5 and above the coldest
# corner of the MELT year is still below freezing and gains ice, which makes "the melt year" a
# name rather than a description and makes the per-cell melt response a mixture of two signs.
# Measured on this box: 4 of 25 cells gain ice at 0.5 and 7 at 0.6, none at 0.4 or below. 0.4 is
# therefore the largest contrast at which every cell loses ice in the melt year, which is the
# most spatial structure the experiment can carry while still meaning what it says.
CONTRAST = float(os.environ.get("FORCING_CONTRAST", 0.4))     # 0 gives the uniform-forcing case
SIC_INIT = float(os.environ.get("SIC_INIT", 0.5))
# the p the two years are reflections about: solved so that its own equilibrium is SIC_INIT, or a
# number to override it (0.5 is the original pairing, kept reachable rather than deleted)
MIRROR_CENTER = os.environ.get("MIRROR_CENTER", "0.5")
# blocks under the centre forcing before the two years begin. Its end state is what both years
# start from, and it is what makes the two amplitudes comparable without contriving the centre.
SPINUP_BLOCKS = int(os.environ.get("SPINUP_BLOCKS", 73))
# how far either year's forcing sits from that centre at its strongest cell. The ceiling is set by
# the segment, since p has to stay in [0,1]; the default is well inside it and was chosen so that
# NEITHER branch saturates -- a melt year that pins every cell at zero measures the bound, not the
# response.
EXCURSION = float(os.environ.get("EXCURSION", 0.3))
FIELDS = ("tas", "rsds", "wind", "rld", "tdps", "tos")
# The builder is the one the arm was FITTED with, on the grid the box runs on -- the pairing
# test_set_cross_resolution.py tabulates. A two-degree arm on a two-degree grid differences
# immediate neighbours with no factor, and that is cross_lap_2deg, not cross_lap, which exists to
# serve those same weights at one degree and multiplies by two.
BUILDER = {("_lap", 2): "cross_lap_2deg", ("_lap", 1): "cross_lap",
           ("_1degc1lap", 1): "cross_lap_oc2_c1", ("_1deglap", 1): "cross_lap_oc2"}

CACHE = C.ROOT / os.environ.get("FORCING_CACHE", "cache_curv_lap")


def load_forcing_population():
    """The northern training population's physical columns, de-normalised.

    box_emulation_v2.load_support does the same reduction, but importing it executes
    box_emulation.py, which loads a weight set no longer on disk, so that import fails at module
    scope. Those files are a curated lineage and are not edited to suit an unrelated caller.
    """
    tr, _, _, _ = L.make_pooled_loaders(
        str(CACHE / "north_train_midband_rld_tdps_gradbasis.npz"),
        str(CACHE / "south_train_midband_rld_tdps_gradbasis.npz"),
        str(CACHE / "north_val_midband_rld_tdps_gradbasis.npz"),
        str(CACHE / "south_val_midband_rld_tdps_gradbasis.npz"),
        feature_set="sic+sst+rsds+rld+sfcwind+tas+tdps", normalize_phys=True,
        batch_size=L.BATCH_SIZE, use_cross=True)
    fn = list(tr.feature_names); X = np.asarray(tr.X, dtype=np.float64)
    d = dict(tas=X[:, fn.index("tas")] * tr.std[5] + tr.mean[5],
             rsds=X[:, fn.index("rsds")] * tr.std[2] + tr.mean[2],
             wind=X[:, fn.index("sfcwind")] * tr.std[4] + tr.mean[4],
             rld=X[:, fn.index("rld")] * tr.rld_std + tr.rld_mean,
             tdps=X[:, fn.index("tdps")] * tr.tdps_std + tr.tdps_mean,
             # the ocean temperature each sample actually had, not the freezing point: the network
             # was trained on the mixed-layer value and melts through it
             tos=np.asarray(tr.tos_raw, dtype=np.float64))
    return d, np.asarray(tr.hemi_label), np.asarray(tr.ocean)


D, HEMI, OC = load_forcing_population()
m_north = (OC > 0) & (HEMI == 0)
t5, t95 = np.percentile(D["tas"][m_north], [5, 95])
COLD = {k: float(D[k][m_north & (D["tas"] <= t5)].mean()) for k in FIELDS}
WARM = {k: float(D[k][m_north & (D["tas"] >= t95)].mean()) for k in FIELDS}
for G in (COLD, WARM):
    G["rls"] = -30.0

# u in [0,1] across the box: a 2-D pattern, so BOTH neighbour directions carry a difference. It is
# rescaled to span the full [0,1] on whatever N is given, so the contrast means the same thing for
# a 3x3 as for a 5x5.
_c = np.cos(2 * np.pi * np.arange(N) / N)
_s = _c[:, None] + _c[None, :]
U = ((_s - _s.min()) / (_s.max() - _s.min())).astype(np.float64)
LATS = np.full(3 * N, LAT, dtype=np.float64)


def mirrored(center):
    """The two years' mixing weights, exact reflections of each other about `center`."""
    d = EXCURSION * (1.0 - CONTRAST * U)       # strongest at u = 0, weakest at u = 1
    return center + d, center - d


def forcing_grid(p):
    """The six fields plus rls, per cell, as the convex combination COLD + p (WARM - COLD)."""
    return {k: (COLD[k] + p * (WARM[k] - COLD[k])).astype(np.float32)
            for k in FIELDS + ("rls",)}


print(f"BOX {N} x {N} cells, biperiodic, on the {GRID}-degree grid at {LAT:.0f}N")
print(f"  {PHASE_BLOCKS} five-day blocks per phase ({PHASE_BLOCKS * 5 / 365.0:.2f} years), "
      f"two phases per run, both orders")
print(f"  excursion {EXCURSION} either side of the mirror centre, spatial contrast {CONTRAST}")
print(f"  initial condition SIC = {SIC_INIT} in every cell: the structure comes from the FORCING, "
      f"not from the initial state")
print("the two endpoint states, each the mean of the coldest/warmest 5% of the north population:")
print("  cold (p=0): " + "  ".join(f"{k}={COLD[k]:.2f}" for k in FIELDS))
print("  warm (p=1): " + "  ".join(f"{k}={WARM[k]:.2f}" for k in FIELDS))


def cross_biperiodic(box, cross_fn):
    """The three columns for an N x N BIPERIODIC box, from the shipped builder unchanged."""
    tiled = np.tile(box, (3, 1)).astype(np.float32)
    return cross_fn(tiled, LATS)[N:2 * N]


def step(box, hist, F, models, norms, gate, cross_fn, zero_cross):
    """One 5-day block for the whole box. hist is three N x N arrays, oldest first."""
    cross = cross_biperiodic(box, cross_fn).reshape(-1, 3).astype(np.float32)
    if zero_cross:
        cross = np.zeros_like(cross)
    sv = box.reshape(-1).astype(np.float32)
    hv = np.stack([h.reshape(-1) for h in hist], axis=1).astype(np.float32)
    f = lambda k: F[k].reshape(-1).astype(np.float32)
    z = np.zeros(sv.size, dtype=np.float32)
    args = (sv, f("tos"), f("rsds"), f("rls"), f("wind"), f("tas"), z, z, f("rld"), f("tdps"))
    sig = lambda x: 1.0 / (1.0 + np.exp(-x))
    gl = sig((gate["gate_low_center"] - sv) / gate["gate_width"])
    gh = (sig((sv - gate["gate_high_center"]) / gate["gate_width_high"])
          if gate.get("gate_high_center") is not None and "high" in models else np.zeros_like(sv))
    gm = np.clip(1.0 - gl - gh, 0.0, 1.0)
    td = {b: R._model_forward(models[b], R.build_rollout_inputs(*args, cross, norms[b]),
                              sv, f("tos"), hv) for b in models}
    tend = gl * td["low"] + gm * td["mid"] + (gh * td["high"] if "high" in td else 0.0)
    nxt = np.clip(sv + tend, 0.0, 1.0).reshape(box.shape).astype(np.float32)
    return nxt, cross, (gl.mean(), gm.mean(), gh.mean())


def equilibrium(p, models, norms, gate, cross_fn, blocks=120, s0=None):
    """SIC a UNIFORM box settles to under a uniform forcing of weight p. The box stays uniform, so
    the neighbour columns are exactly zero and this is the local map's own fixed point."""
    box = np.full((N, N), SIC_INIT if s0 is None else s0, dtype=np.float32)
    hist = [box.copy(), box.copy(), box.copy()]
    F = {k: np.full((N, N), COLD[k] + p * (WARM[k] - COLD[k]), dtype=np.float32)
         for k in FIELDS + ("rls",)}
    last = []
    for _ in range(blocks):
        nxt, _, _ = step(box, hist, F, models, norms, gate, cross_fn, False)
        last.append(float(nxt.mean()))
        hist = [hist[1], hist[2], box.copy()]
        box = nxt
    return float(np.mean(last[-10:]))


def solve_center(models, norms, gate, cross_fn, target, lo=0.0, hi=1.0, iters=24):
    """The forcing weight whose own equilibrium is `target`, by bisection.

    This is the state the two years have to be reflections about if their amplitudes are to be
    compared. It is solved against the model being run rather than assumed, because it is a
    property of the model and not of the experiment: for the shipped two-degree arm it is nowhere
    near p = 1/2. The response falls with p, so the bracket is inverted.
    """
    e_lo, e_hi = equilibrium(lo, models, norms, gate, cross_fn), equilibrium(hi, models, norms, gate, cross_fn)
    if not (e_hi <= target <= e_lo):
        raise SystemExit(f"SIC_INIT={target} is outside this segment's equilibria "
                         f"[{e_hi:.4f}, {e_lo:.4f}]: no centre exists, lower or raise SIC_INIT")
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if equilibrium(mid, models, norms, gate, cross_fn) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def spinup(center, models, norms, gate, cross_fn, zero_cross=False):
    """The box under the CENTRE forcing, from SIC_INIT, for SPINUP_BLOCKS blocks.

    The centre forcing is uniform, so this ends uniform whatever it started from, and what it ends
    at is the equilibrium the two years are excursions about. Returning the history as well lets
    both years begin with the same three-step memory the spin-up left, rather than a stationary one.
    """
    box = np.full((N, N), SIC_INIT, dtype=np.float32)
    hist = [box.copy(), box.copy(), box.copy()]
    F = {k: np.full((N, N), COLD[k] + center * (WARM[k] - COLD[k]), dtype=np.float32)
         for k in FIELDS + ("rls",)}
    traj = []
    for _ in range(SPINUP_BLOCKS):
        nxt, _, _ = step(box, hist, F, models, norms, gate, cross_fn, zero_cross)
        traj.append(float(nxt.mean()))
        hist = [hist[1], hist[2], box.copy()]
        box = nxt
    return box, hist, traj


def run(models, norms, gate, cross_fn, order, F_MELT, F_FREEZE, start, start_hist,
        zero_cross=False):
    box = start.copy()
    hist = [h.copy() for h in start_hist]
    rec = []
    for phase in order:
        F = F_FREEZE if phase == "freeze" else F_MELT
        for _ in range(PHASE_BLOCKS):
            nxt, cross, gw = step(box, hist, F, models, norms, gate, cross_fn, zero_cross)
            rec.append(dict(phase=phase, mean=float(nxt.mean()), lo=float(nxt.min()),
                            hi=float(nxt.max()), spread=float(nxt.std()),
                            grad=float(np.abs(cross[:, 1]).mean()),
                            curv=float(np.abs(cross[:, 2]).mean()),
                            gl=float(gw[0]), gm=float(gw[1]), gh=float(gw[2]),
                            field=nxt.copy()))
            hist = [hist[1], hist[2], box.copy()]
            box = nxt
    return rec


def tail(rec, phase_index, n=10):
    seg = rec[phase_index * PHASE_BLOCKS:(phase_index + 1) * PHASE_BLOCKS]
    return {k: float(np.mean([r[k] for r in seg[-n:]])) for k in
            ("mean", "lo", "hi", "spread", "grad", "curv")}


def tail_field(rec, phase_index):
    return rec[(phase_index + 1) * PHASE_BLOCKS - 1]["field"]


results, control, CENTERS = {}, {}, {}
for name in SETS:
    spec = C.SETS[name]
    lm, mid, hi, gate = spec[0], spec[1], spec[2], spec[3]
    if any(v is None for v in gate.values()):
        raise SystemExit(f"{name}: the registry gate is unswept ({gate}); sweep it before reporting")
    # the cache marker, with the architecture and loss markers stripped -- the same reduction
    # cross_for uses, so a band named *_lap_gatehead reads as the _lap cache it was trained on
    base = C._CACHE_BASE(lm)
    marker = next((m for (m, g) in BUILDER if base.endswith(m) and g == GRID), None)
    if marker is None:
        raise SystemExit(f"{name}: no builder registered for its suffix on the {GRID}-degree grid")
    cross_fn = getattr(C, BUILDER[(marker, GRID)])
    models, norms = C.load(lm, hi, mid)
    print(f"\n{'=' * 104}\n{name}   builder {cross_fn.__name__}   grid {GRID} deg   gate {gate}")
    # the centre first, because everything the two years are is defined relative to it
    if MIRROR_CENTER == "equilibrium":
        center = solve_center(models, norms, gate, cross_fn, SIC_INIT)
        print(f"  MIRROR CENTRE solved for this set: p = {center:.4f}, the forcing whose own")
        print(f"  equilibrium is SIC {SIC_INIT:g}.")
    else:
        center = float(MIRROR_CENTER)
        print(f"  MIRROR CENTRE p = {center:.4f}, the midpoint of the segment between the two "
              f"endpoint climatologies")
    P_MELT, P_FREEZE = mirrored(center)
    if P_MELT.max() > 1.0 or P_FREEZE.min() < 0.0:
        raise SystemExit(f"EXCURSION={EXCURSION} runs off the segment at centre {center:.4f} "
                         f"(p from {P_FREEZE.min():.3f} to {P_MELT.max():.3f}); lower it")
    F_MELT, F_FREEZE = forcing_grid(P_MELT), forcing_grid(P_FREEZE)
    CENTERS[name] = [center, P_MELT, P_FREEZE, None, None]
    print(f"  melt year   p {P_MELT.min():.3f} to {P_MELT.max():.3f}   "
          f"tas {F_MELT['tas'].min():.2f} to {F_MELT['tas'].max():.2f} K")
    print(f"  freeze year p {P_FREEZE.min():.3f} to {P_FREEZE.max():.3f}   "
          f"tas {F_FREEZE['tas'].min():.2f} to {F_FREEZE['tas'].max():.2f} K")
    print(f"  mirror check: max |p_melt + p_freeze - 2*centre| = "
          f"{np.abs(P_MELT + P_FREEZE - 2 * center).max():.2e}")
    # the spin-up: both years start from the centre forcing's own equilibrium, so the two
    # amplitudes are excursions about the state the two forcings reflect about
    start, start_hist, sp_traj = spinup(center, models, norms, gate, cross_fn)
    start0, start0_hist, _ = spinup(center, models, norms, gate, cross_fn, zero_cross=True)
    S_START = float(start.mean())
    CENTERS[name][3], CENTERS[name][4] = S_START, np.array(sp_traj)
    print(f"  SPIN-UP {SPINUP_BLOCKS} blocks under the centre forcing, from SIC {SIC_INIT:g}: "
          f"ends at SIC {S_START:.4f}")
    print(f"    spread across cells {float(start.std()):.2e} (the centre forcing is uniform, so "
          f"this is zero to rounding)")
    print(f"    drift over the last 10 blocks {np.ptp(sp_traj[-10:]):.2e}: "
          f"{'converged' if np.ptp(sp_traj[-10:]) < 1e-3 else 'NOT CONVERGED, raise SPINUP_BLOCKS'}")
    print(f"  the two years are measured from THIS state, not from {SIC_INIT:g}")
    for order in (("melt", "freeze"), ("freeze", "melt")):
        rec = run(models, norms, gate, cross_fn, order, F_MELT, F_FREEZE, start, start_hist)
        results[(name, order)] = rec
        control[(name, order)] = run(models, norms, gate, cross_fn, order, F_MELT, F_FREEZE,
                                     start0, start0_hist, zero_cross=True)
        print(f"\n  ORDER {order[0]} -> {order[1]}")
        print(f"    {'block':>6s} {'phase':>7s} | {'mean SIC':>9s} {'min':>7s} {'max':>7s} "
              f"{'spread':>7s} | {'|grad_we|':>10s} {'|curv|':>8s} | {'low':>5s} {'mid':>5s} {'high':>5s}")
        marks = sorted({i for i in [0, 4, 19, PHASE_BLOCKS - 1, PHASE_BLOCKS, PHASE_BLOCKS + 4,
                                    PHASE_BLOCKS + 19, 2 * PHASE_BLOCKS - 1] if 0 <= i < len(rec)})
        for i in marks:
            r = rec[i]
            print(f"    {i + 1:>6d} {r['phase']:>7s} | {r['mean']:9.4f} {r['lo']:7.4f} {r['hi']:7.4f} "
                  f"{r['spread']:7.4f} | {r['grad']:10.5f} {r['curv']:8.5f} | "
                  f"{r['gl']:5.2f} {r['gm']:5.2f} {r['gh']:5.2f}")
        for pi, lab in enumerate(order):
            a = tail(rec, pi)
            print(f"    end of phase {pi + 1} ({lab:>6s}): mean {a['mean']:.4f}  "
                  f"range {a['lo']:.4f}-{a['hi']:.4f}  spread {a['spread']:.4f}  "
                  f"|grad| {a['grad']:.5f}  |curv| {a['curv']:.5f}")

print(f"\n{'=' * 104}\nPATH DEPENDENCE: the two orders end under the SAME forcing by different"
      f" routes.\nA nonzero difference is memory the model still carries after a year of that"
      f" forcing.\n")
print(f"  {'set':>12s} {'final forcing':>14s} | {'reached second':>15s} {'reached first':>14s} "
      f"{'difference':>11s} | {'max cell':>9s}")
for name in SETS:
    for lab, a_key, b_key in (("freeze", ("melt", "freeze"), ("freeze", "melt")),
                              ("melt", ("freeze", "melt"), ("melt", "freeze"))):
        fa = tail_field(results[(name, a_key)], 1)     # that forcing applied SECOND
        fb = tail_field(results[(name, b_key)], 0)     # the same forcing applied FIRST
        print(f"  {name:>12s} {lab:>14s} | {fa.mean():15.5f} {fb.mean():14.5f} "
              f"{fa.mean() - fb.mean():+11.5f} | {np.abs(fa - fb).max():9.5f}")

print(f"\n{'=' * 104}\nNEIGHBOUR EFFECT: the identical runs with the three cross columns forced to"
      f" zero.\nThe columns stay live here because the FORCING varies in space, so no uniform state"
      f" is a fixed point.\n")
print(f"  {'set':>12s} {'order':>14s} {'phase':>7s} | {'mean on':>9s} {'mean off':>9s} "
      f"{'delta':>9s} | {'spread on':>10s} {'spread off':>11s} {'delta':>9s} | {'|curv| on':>10s}")
for name in SETS:
    for order in (("melt", "freeze"), ("freeze", "melt")):
        A, B = results[(name, order)], control[(name, order)]
        for pi in (0, 1):
            a, b = tail(A, pi), tail(B, pi)
            print(f"  {name:>12s} {order[0] + '->' + order[1]:>14s} {order[pi]:>7s} | "
                  f"{a['mean']:9.4f} {b['mean']:9.4f} {a['mean'] - b['mean']:+9.4f} | "
                  f"{a['spread']:10.4f} {b['spread']:11.4f} "
                  f"{a['spread'] - b['spread']:+9.4f} | {a['curv']:10.5f}")

# [2026-12-09] the output name carries the settings that change the run. A PHASE_BLOCKS=146
# convergence check was run earlier today and wrote to the bare name, silently replacing the
# default run's fields while the default run's LOG stayed on disk beside them -- a figure drawn
# from that npz and described from that log would have been two different integrations. Only the
# default settings keep the bare name.
_sfx = "" if (PHASE_BLOCKS == 73 and N == 5 and CONTRAST == 0.4 and GRID == 2
              and MIRROR_CENTER == "0.5" and EXCURSION == 0.3 and SPINUP_BLOCKS == 73) else \
       f"_n{N}_pb{PHASE_BLOCKS}_c{CONTRAST:g}_g{GRID}_e{EXCURSION:g}_m{MIRROR_CENTER}"
OUT = C.ROOT / "report_figures" / f"box_cycle_multicell{_sfx}.npz"
# sic_init and the two endpoint climatologies travel with the fields, so a figure can draw the
# t=0 state and name the forcing without hardcoding either
# the bare p_melt/p_freeze are the FIRST set's, which is what the figure scripts read; every set's
# own pair and centre travel beside them under its name
_c0, _pm0, _pf0, _s0, _sp0 = CENTERS[SETS[0]]
# sic_init is the SPUN-UP state, which is what both years start from and what the amplitudes are
# measured against; sic_seed is the number the spin-up itself began at and is not a result
np.savez(OUT, u=U, p_melt=_pm0, p_freeze=_pf0, center=_c0, excursion=EXCURSION,
         spinup=_sp0, spinup_blocks=SPINUP_BLOCKS, sic_seed=SIC_INIT,
         **{f"center|{k}": v[0] for k, v in CENTERS.items()},
         **{f"p_melt|{k}": v[1] for k, v in CENTERS.items()},
         **{f"p_freeze|{k}": v[2] for k, v in CENTERS.items()},
         **{f"spinup|{k}": v[4] for k, v in CENTERS.items()},
         n=N, grid=GRID, lat=LAT,
         contrast=CONTRAST, phase_blocks=PHASE_BLOCKS, sic_init=_s0,
         forcing_fields=np.array(FIELDS),
         cold=np.array([COLD[k] for k in FIELDS]), warm=np.array([WARM[k] for k in FIELDS]),
         **{f"{nm}|{o[0]}-{o[1]}|{'off' if z else 'on'}":
            np.stack([r["field"] for r in (control if z else results)[(nm, o)]])
            for nm in SETS for o in (("melt", "freeze"), ("freeze", "melt")) for z in (0, 1)})
print(f"\nfields saved to {OUT}")
print("BOX_CYCLE_MULTICELL_DONE")
