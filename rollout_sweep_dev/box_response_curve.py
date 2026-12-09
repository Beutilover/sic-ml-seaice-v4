"""WHERE THE MELT/FREEZE AMPLITUDE SYMMETRY COMES FROM: the equilibrium response curve.

box_cycle_asymmetry.py reports that the two branches of the forced cycle move the same distance in
opposite directions (dF = +0.3406, dM = -0.3401, ratio 1.00 in the box mean). That is a stronger
statement than the experiment was built to make, and two deflationary explanations have to be ruled
out before it is read as a property of the model.

  (1) THE START. The amplitudes are measured from SIC_INIT = 0.5, a number chosen for the
      experiment, not derived from it. If the equilibrium under the MIDPOINT forcing p = 0.5 also
      sits near SIC 0.5, then "equal and opposite about the start" and "equal and opposite about the
      attractor the two years are reflections about" are the same statement and the symmetry is
      about the response curve. If it does not, the reported symmetry is a cancellation between an
      offset start and an asymmetric response, and it is an artefact of the chosen start.

  (2) THE ENDPOINTS. The forcing is a convex combination of the mean coldest 5% and the mean
      warmest 5% of the northern training population. Those two states are a property of ERA5 and
      of a percentile cut, so it is entirely possible that THIS pair happens to straddle the
      model's response in a way that looks symmetric, and another pair would not. The test is to
      redo the curve with the cut moved and see whether the symmetry moves with it.

The object that answers both is the same one: SIC at equilibrium as a function of a UNIFORM p. The
forcing is uniform here on purpose -- that makes the box zero-dimensional and the neighbour columns
exactly zero, which is the right thing for this measurement, because the question is about the
local map's response to the forcing and not about what the neighbours do with it.

Two further things the curve gives for free:

  ENERGY RATHER THAN p. p is a mixing weight, so symmetry in p is not symmetry in anything
      physical. The same open-water budget box_cycle_energy_symmetry.py uses is evaluated at each p,
      so the response can be read against the energy the surface actually exchanges. A symmetry
      that holds in p and breaks in energy is a statement about the straight line in field space,
      not about the model.
  UNIQUENESS. Every p is integrated from SIC 0 and from SIC 1. A gap between the two is
      bistability, which this project has had before, and if it exists at any p on this segment
      then "the equilibrium" is the wrong phrase for that p.

WHAT IT FOUND, 2026-12-09, s64wtghw at two degrees (report_figures/box_response_curve.log):
both deflationary explanations above are REAL and the amplitude symmetry does not survive them.
The midpoint equilibrium is SIC 0.6028, not 0.5, so the cycle's measure is displacement from a
start that is not the attractor; and the curve is strongly ASYMMETRIC about p = 0.5 -- at the
displacement the cycle uses, the melt side moves 2.29x as far as the freeze side, rising to 3.31x
and 5.82x as the percentile cut is widened. The ratio 1.00 the cycle reports is assembled by two
steps of 0.01-0.09 in SIC that happen to cancel (see the DECOMPOSITION section at the end), so it
is a property of the chosen start, contrast and spatial pattern and must not be reported as a
symmetry of the model. One further finding: the 5% segment is BISTABLE at p = 0.15, gap 0.0337
between the two starts, in the high band's gate transition; the 15% and 30% segments are not.

Usage: box_response_curve.py [set_name]        default s64wtghw
Env:   BLOCKS=150  N=5  LAT=80  GRID=2  PCTS=5,15,30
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
R.TOS_FILL_WIDTH, R.TOS_FILL_CENTER = 0.0, 0.30

SET = sys.argv[1] if len(sys.argv) > 1 else "s64wtghw"
N = int(os.environ.get("N", 5))
GRID = int(os.environ.get("GRID", 2))
LAT = float(os.environ.get("LAT", 80.0))
BLOCKS = int(os.environ.get("BLOCKS", 150))        # ~2 years, well past the 1/e times of 2-5 blocks
PCTS = [float(x) for x in os.environ.get("PCTS", "5,15,30").split(",")]
FIELDS = ("tas", "rsds", "wind", "rld", "tdps", "tos")
BUILDER = {("_lap", 2): "cross_lap_2deg", ("_lap", 1): "cross_lap",
           ("_1degc1lap", 1): "cross_lap_oc2_c1", ("_1deglap", 1): "cross_lap_oc2"}
CACHE = C.ROOT / os.environ.get("FORCING_CACHE", "cache_curv_lap")
LATS = np.full(3 * N, LAT, dtype=np.float64)
PGRID = np.round(np.arange(0.0, 1.0001, 0.05), 3)

# the open-water budget of box_emulation.py, reproduced as in box_cycle_energy_symmetry.py
RD, CP, CD = 287.0, 1004.0, 0.9e-3
RV, SIG, EPS_LW = 461.53, 5.670374419e-8, 0.98
LV, T0, E0, EPSM = 2501.0e3, 273.15, 610.78, 0.622
ALB_W, T_F, PS = 0.06, 271.35, 0.98e5
esat_w = lambda T: E0 * np.exp(LV / RV * (1 / T0 - 1 / T))


def f_open(tas, tdps, rld, rsds, wind, ps=PS):
    """Energy open water at the freezing point loses, W/m2, positive = freezing."""
    K = (ps / (RD * tas)) * CD * wind
    q_a, q_s = EPSM * esat_w(tdps) / ps, EPSM * esat_w(T_F) / ps
    return (EPS_LW * SIG * T_F ** 4 - rld - (1 - ALB_W) * rsds
            + K * CP * (T_F - tas) + LV * K * (q_s - q_a))


def load_forcing_population():
    """The northern training population's physical columns, de-normalised. See box_cycle_multicell."""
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
             tos=np.asarray(tr.tos_raw, dtype=np.float64))
    return d, np.asarray(tr.hemi_label), np.asarray(tr.ocean)


D, HEMI, OC = load_forcing_population()
M_NORTH = (OC > 0) & (HEMI == 0)


def endpoints(pct):
    """Mean of the coldest and warmest `pct` per cent of the north population, by air temperature."""
    lo, hi = np.percentile(D["tas"][M_NORTH], [pct, 100.0 - pct])
    cold = {k: float(D[k][M_NORTH & (D["tas"] <= lo)].mean()) for k in FIELDS}
    warm = {k: float(D[k][M_NORTH & (D["tas"] >= hi)].mean()) for k in FIELDS}
    cold["rls"] = warm["rls"] = -30.0
    return cold, warm


def step(box, hist, F, models, norms, gate, cross_fn):
    cross = cross_fn(np.tile(box, (3, 1)).astype(np.float32), LATS)[N:2 * N] \
        .reshape(-1, 3).astype(np.float32)
    sv = box.reshape(-1).astype(np.float32)
    hv = np.stack([h.reshape(-1) for h in hist], axis=1).astype(np.float32)
    f = lambda k: np.full(sv.size, F[k], dtype=np.float32)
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
    return np.clip(sv + tend, 0.0, 1.0).reshape(box.shape).astype(np.float32), (gl.mean(), gm.mean(), gh.mean())


def equilibrium(F, models, norms, gate, cross_fn, s0):
    """Integrate a UNIFORM box from s0 under time-constant uniform forcing; return the last state."""
    box = np.full((N, N), s0, dtype=np.float32)
    hist = [box.copy(), box.copy(), box.copy()]
    gw = (0.0, 0.0, 0.0)
    traj = []
    for _ in range(BLOCKS):
        nxt, gw = step(box, hist, F, models, norms, gate, cross_fn)
        traj.append(float(nxt.mean()))
        hist = [hist[1], hist[2], box.copy()]
        box = nxt
    # the last ten blocks, so a residual drift shows up as a spread rather than as a value
    return float(np.mean(traj[-10:])), float(np.ptp(traj[-10:])), gw


spec = C.SETS[SET]
lm, mid, hi, gate = spec[0], spec[1], spec[2], spec[3]
base = C._CACHE_BASE(lm)
marker = next((m for (m, g) in BUILDER if base.endswith(m) and g == GRID), None)
if marker is None:
    raise SystemExit(f"{SET}: no builder registered for its suffix on the {GRID}-degree grid")
cross_fn = getattr(C, BUILDER[(marker, GRID)])
models, norms = C.load(lm, hi, mid)
print(f"SET={SET}   builder {cross_fn.__name__}   grid {GRID} deg at {LAT:.0f}N   "
      f"{BLOCKS} blocks ({BLOCKS * 5} days) per point   gate {gate}")
print("UNIFORM forcing, so the box is 0-D and the three neighbour columns are exactly zero: this\n"
      "measures the local map's response to the forcing, which is what the symmetry question is about.\n")

CURVES = {}
for pct in PCTS:
    COLD, WARM = endpoints(pct)
    span = {k: WARM[k] - COLD[k] for k in FIELDS}
    print("=" * 108)
    print(f"ENDPOINTS: the coldest and warmest {pct:g}% of the north population")
    print("  cold (p=0): " + "  ".join(f"{k}={COLD[k]:.2f}" for k in FIELDS))
    print("  warm (p=1): " + "  ".join(f"{k}={WARM[k]:.2f}" for k in FIELDS))
    print(f"  span in tas {span['tas']:+.2f} K   rsds {span['rsds']:+.1f} W/m2   "
          f"tos {span['tos']:+.2f} K")
    rows = []
    for p in PGRID:
        F = {k: COLD[k] + p * span[k] for k in FIELDS}
        F["rls"] = -30.0
        e_lo, d_lo, gw = equilibrium(F, models, norms, gate, cross_fn, 0.0)
        e_hi, d_hi, _ = equilibrium(F, models, norms, gate, cross_fn, 1.0)
        fo = f_open(F["tas"], F["tdps"], F["rld"], F["rsds"], F["wind"])
        rows.append((p, e_lo, e_hi, max(d_lo, d_hi), fo, gw))
    CURVES[pct] = rows
    print(f"\n  {'p':>5s} | {'tas':>7s} {'F_open':>8s} | {'eq from 0':>10s} {'eq from 1':>10s} "
          f"{'gap':>7s} {'drift':>7s} | {'low':>5s} {'mid':>5s} {'high':>5s}")
    for p, e_lo, e_hi, dr, fo, gw in rows:
        print(f"  {p:5.2f} | {COLD['tas'] + p * span['tas']:7.2f} {fo:8.1f} | "
              f"{e_lo:10.4f} {e_hi:10.4f} {abs(e_hi - e_lo):7.4f} {dr:7.4f} | "
              f"{gw[0]:5.2f} {gw[1]:5.2f} {gw[2]:5.2f}")
    gaps = np.array([abs(r[2] - r[1]) for r in rows])
    print(f"\n  UNIQUENESS: largest gap between the two starts over the segment = {gaps.max():.4f} "
          f"at p = {PGRID[gaps.argmax()]:.2f}")
    print("  " + ("so every p on this segment has ONE equilibrium and 'the equilibrium' is well posed."
                  if gaps.max() < 0.01 else
                  "so at least one p is BISTABLE and the curve below is start-dependent there."))

    eq = np.array([r[1] for r in rows])
    fo = np.array([r[4] for r in rows])
    i50 = int(np.argmin(np.abs(PGRID - 0.5)))
    print(f"\n  (1) THE START. equilibrium under the midpoint forcing p = 0.50 is "
          f"SIC {eq[i50]:.4f};")
    print(f"      the cycle experiment starts every run at SIC 0.5000, a difference of "
          f"{eq[i50] - 0.5:+.4f}.")
    print(f"\n  (2) ANTISYMMETRY of the curve about p = 0.50, which is what a symmetric amplitude")
    print(f"      requires. Both displacements are measured from eq(0.5), the state the two")
    print(f"      forcings are reflections about, so the residual is zero for a symmetric response:")
    print(f"      {'d':>5s} | {'eq(0.5-d)':>10s} {'eq(0.5+d)':>10s} | {'melt side':>10s} "
          f"{'freeze side':>12s} {'residual':>9s} {'|melt/freeze|':>14s} | {'dF_open frz':>12s} "
          f"{'dF_open melt':>13s} {'ratio':>7s}")
    for d in (0.10, 0.20, 0.30, 0.40, 0.50):
        ia, ib = int(np.argmin(np.abs(PGRID - (0.5 - d)))), int(np.argmin(np.abs(PGRID - (0.5 + d))))
        # p above 0.5 is the WARM side, so it is the melt displacement; p below is the freeze one
        d_melt, d_freeze = eq[ib] - eq[i50], eq[ia] - eq[i50]
        r = abs(d_melt) / abs(d_freeze) if abs(d_freeze) > 1e-9 else np.inf
        dfm, dfp = fo[ia] - fo[i50], fo[ib] - fo[i50]
        print(f"      {d:5.2f} | {eq[ia]:10.4f} {eq[ib]:10.4f} | {d_melt:+10.4f} "
              f"{d_freeze:+12.4f} {d_melt + d_freeze:+9.4f} {r:14.2f} | {dfm:+12.1f} {dfp:+13.1f} "
              f"{abs(dfm) / max(abs(dfp), 1e-9):7.2f}")
    print(f"      (the cycle experiment's box-mean p is 0.80 for the melt year and 0.20 for the\n"
          f"       freeze year, so d = 0.30 is the row it corresponds to.)")

print("=" * 108)
print("ACROSS THE ENDPOINT PAIRS: is the symmetry a property of THIS cut?")
print("  the first group measures both displacements from the ATTRACTOR eq(0.5); the second from the")
print("  cycle experiment's SIC 0.5 start, which is a different state.")
print(f"  {'pct':>5s} | {'eq(0.5)':>8s} {'eq(0.2)':>8s} {'eq(0.8)':>8s} | "
      f"{'melt side':>10s} {'freeze side':>12s} {'|melt/freeze|':>14s} | "
      f"{'dF+dM re 0.5':>13s} {'|dF/dM|':>8s}")
for pct in PCTS:
    eq = np.array([r[1] for r in CURVES[pct]])
    i2, i5, i8 = (int(np.argmin(np.abs(PGRID - x))) for x in (0.2, 0.5, 0.8))
    d_melt, d_freeze = eq[i8] - eq[i5], eq[i2] - eq[i5]
    dF, dM = eq[i2] - 0.5, eq[i8] - 0.5          # freeze raises SIC, melt lowers it
    print(f"  {pct:5g} | {eq[i5]:8.4f} {eq[i2]:8.4f} {eq[i8]:8.4f} | {d_melt:+10.4f} "
          f"{d_freeze:+12.4f} {abs(d_melt) / max(abs(d_freeze), 1e-9):14.2f} | {dF + dM:+13.4f} "
          f"{abs(dF) / max(abs(dM), 1e-9):8.2f}")
print("  the last two columns are the cycle experiment's own measure -- displacement from the SIC 0.5")
print("  START rather than from the attractor -- evaluated on this curve, so they are directly")
print("  comparable to dF + dM = +0.0004 and the ratio 1.00 box_cycle_asymmetry.py reports.")

# --- where the cycle experiment's ratio 1.00 actually comes from ----------------------------------
# The curve above is measured under UNIFORM forcing, one p at a time. The cycle experiment forces
# every cell differently and lets them talk, so there are two steps between the two numbers, and
# this is the arithmetic that says how big each one is. The control run -- the same experiment with
# the three cross columns forced to zero -- is the intermediate state: cells at their own p, not
# yet coupled. Its means are read from the npz the run saved, not retyped.
print("\n" + "=" * 108)
print("DECOMPOSITION: the cycle experiment's amplitude symmetry is not on this curve, so what")
print("closes the gap? Two steps, on the default 5% endpoints, contrast 0.4, start SIC 0.5.\n")
NPZ = C.ROOT / "report_figures" / "box_cycle_multicell.npz"
eq5 = np.array([r[1] for r in CURVES[PCTS[0]]])
E = lambda q: np.interp(q, PGRID, eq5)
if not NPZ.exists():
    print(f"  SKIPPED: {NPZ} is not there. Run box_cycle_multicell.py at its defaults first; this")
    print("  section needs that run's neighbours-on and neighbours-off box means.")
elif abs(PCTS[0] - 5.0) > 1e-9:
    print(f"  SKIPPED: the cycle experiment uses the 5% endpoints and PCTS starts at {PCTS[0]:g}.")
else:
    Z = np.load(NPZ)
    cN, cC = int(Z["n"]), float(Z["contrast"])
    s0 = float(Z["sic_init"])
    uu = Z["u"]
    p_m, p_f = Z["p_melt"], Z["p_freeze"]
    on_m = float(Z[f"{SET}|freeze-melt|on"][-1].mean())
    on_f = float(Z[f"{SET}|melt-freeze|on"][-1].mean())
    off_m = float(Z[f"{SET}|freeze-melt|off"][-1].mean())
    off_f = float(Z[f"{SET}|melt-freeze|off"][-1].mean())
    stages = [("the curve read at the box-MEAN p", E(p_m.mean()), E(p_f.mean()),
               "one point of the curve above"),
              ("the curve averaged over the cells' own p", E(p_m).mean(), E(p_f).mean(),
               "predicted, no coupling"),
              ("measured with the cross columns ZEROED", off_m, off_f,
               "box_cycle_multicell.npz, control"),
              ("measured with the cross columns LIVE", on_m, on_f,
               "box_cycle_multicell.npz, the experiment")]
    DECOMP = dict(labels=np.array([s[0] for s in stages]),
                  melt=np.array([s[1] for s in stages]),
                  freeze=np.array([s[2] for s in stages]), start=s0)
    print(f"  {'stage':>40s} | {'melt eq':>8s} {'freeze eq':>9s} | {'dM':>8s} {'dF':>8s} "
          f"{'dF+dM':>8s} {'|dF/dM|':>8s} |")
    for lab, em, ef, note in stages:
        a, b = em - s0, ef - s0
        print(f"  {lab:>40s} | {em:8.4f} {ef:9.4f} | {a:+8.4f} {b:+8.4f} {a + b:+8.4f} "
              f"{abs(b) / max(abs(a), 1e-9):8.2f} | {note}")
    print(f"\n  the predicted and measured no-coupling means agree to "
          f"{abs(E(p_m).mean() - off_m):.4f} (melt) and {abs(E(p_f).mean() - off_f):.4f} (freeze),")
    print("  so the second stage IS the spatial average and needs no further mechanism. The two")
    print("  steps each move the box mean by 0.01-0.09 in SIC, against the +0.0004 residual the")
    print("  symmetry is quoted at: the spatial average carries the ratio past 1 and the neighbour")
    print("  coupling brings it back. The symmetry is therefore a property of this experiment's")
    print("  start, contrast and spatial pattern, NOT a symmetry the model has.")
# --- the arrays, so the figure is drawn from the run and not from a parsed log -------------------
OUT = C.ROOT / "report_figures" / "box_response_curve.npz"
_dec = {f"decomp_{k}": v for k, v in (DECOMP.items() if "DECOMP" in dir() else ())}
np.savez(OUT, **_dec, p=PGRID, pcts=np.array(PCTS), blocks=BLOCKS, set=np.array(SET), grid=GRID, lat=LAT,
         gate=np.array([gate.get(k) if gate.get(k) is not None else np.nan for k in
                        ("gate_low_center", "gate_width", "gate_high_center", "gate_width_high")]),
         **{f"{tag}|{pct:g}": np.array(v) for pct in PCTS for tag, v in (
             ("eq_from0", [r[1] for r in CURVES[pct]]),
             ("eq_from1", [r[2] for r in CURVES[pct]]),
             ("drift", [r[3] for r in CURVES[pct]]),
             ("f_open", [r[4] for r in CURVES[pct]]),
             ("gates", [list(r[5]) for r in CURVES[pct]]),
             ("cold", [endpoints(pct)[0][k] for k in FIELDS]),
             ("warm", [endpoints(pct)[1][k] for k in FIELDS]))},
         forcing_fields=np.array(FIELDS))
print(f"\ncurves saved to {OUT}")
print("BOX_RESPONSE_CURVE_DONE")
