"""Is the melt/freeze forcing of box_cycle_multicell.py symmetric in ENERGY, or only in p?

box_cycle_asymmetry.py rests on the two years being equal and opposite excursions about a midpoint
state. That is exact in the MIXING WEIGHT: p_melt + p_freeze = 1 in every cell, in all six fields
at once. It does not follow that it is exact in the energy the surface actually exchanges, because
the surface budget is not linear in p -- the Stefan-Boltzmann term goes as the fourth power of a
temperature, the latent term goes as the saturation vapour pressure, and the shortwave term swings
from 9.6 to 200 W/m2 across the segment. An asymmetry in the FORCING would masquerade as an
asymmetry in the model's RESPONSE, and the rate result (freeze reaches its equilibrium in 10 days,
melt in 25) is exactly the kind of number that would be wrong if it did.

So the excursion is measured rather than assumed, in the same open-water energy balance the rest of
this project's box files use: F_open, the energy open water at the freezing point loses, positive
when it is freezing. The quantity that matters is not F_open itself but its displacement from the
MIDPOINT state, because that is what "equal and opposite" has to mean here:

    dF_freeze = F_open(freeze-year forcing) - F_open(centre)        expected > 0
    dF_melt   = F_open(melt-year forcing)   - F_open(centre)        expected < 0

The centre is the forcing the two years are reflections about, read from the run's own npz; it is
solved so that its equilibrium is the concentration the box starts from, and for the shipped
two-degree arm it is nowhere near p = 1/2.

and the question is whether |dF_freeze| and |dF_melt| agree, cell by cell and in the box mean.

This is a property of the EXPERIMENT, not of the model: no network is loaded and no rollout is run.

Usage: box_cycle_energy_symmetry.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import central_pack_rollout as C

# the open-water budget of box_emulation.py, reproduced here because importing that file executes
# a model load against a weight set that is no longer on disk
RD, CP, CD = 287.0, 1004.0, 0.9e-3
RV, SIG, EPS_LW = 461.53, 5.670374419e-8, 0.98
LV, T0, E0, EPSM = 2501.0e3, 273.15, 610.78, 0.622
ALB_W, T_F, PS = 0.06, 271.35, 0.98e5
esat_w = lambda T: E0 * np.exp(LV / RV * (1 / T0 - 1 / T))
e_from_td = lambda td: esat_w(td)


def f_open(tas, tdps, rld, rsds, wind, ps=PS):
    """Energy the open water at the freezing point loses, W/m2, positive = freezing."""
    rho = ps / (RD * tas)
    K = rho * CD * wind
    q_a = EPSM * e_from_td(tdps) / ps
    q_s = EPSM * esat_w(T_F) / ps
    return (EPS_LW * SIG * T_F ** 4 - rld - (1 - ALB_W) * rsds
            + K * CP * (T_F - tas) + LV * K * (q_s - q_a))


Z = np.load(C.ROOT / "report_figures" / "box_cycle_multicell.npz")
N = int(Z["n"])
P_MELT, P_FREEZE, U = Z["p_melt"], Z["p_freeze"], Z["u"]
FIELDS = [str(f) for f in Z["forcing_fields"]]
COLD, WARM = Z["cold"], Z["warm"]
at = lambda p, k: COLD[FIELDS.index(k)] + p * (WARM - COLD)[FIELDS.index(k)]
F_of = lambda p: f_open(at(p, "tas"), at(p, "tdps"), at(p, "rld"), at(p, "rsds"), at(p, "wind"))

CENTER = float(Z["center"]) if "center" in Z.files else 0.5
P_MID = np.full_like(P_MELT, CENTER)
Fm, Ff, Fmid = F_of(P_MELT), F_of(P_FREEZE), F_of(P_MID)
dm, df = Fm - Fmid, Ff - Fmid

print(f"{N}x{N} box, open-water energy balance F_open (W/m2, positive = freezing)\n")
print(f"  centre state p = {CENTER:.4f} is the same in every cell by construction: "
      f"F_open = {Fmid.flat[0]:+.2f} W/m2")
print(f"  melt year   F_open from {Fm.min():+8.2f} to {Fm.max():+8.2f}")
print(f"  freeze year F_open from {Ff.min():+8.2f} to {Ff.max():+8.2f}\n")
print(f"  {'cell u':>7s} | {'p melt':>7s} {'p freeze':>9s} | {'dF melt':>9s} {'dF freeze':>10s} "
      f"| {'sum':>8s} {'|freeze|/|melt|':>16s}")
for idx in np.argsort(U.ravel()):
    a, b = divmod(int(idx), N)
    r = abs(df[a, b]) / abs(dm[a, b]) if abs(dm[a, b]) > 1e-9 else np.inf
    print(f"  {U[a, b]:7.3f} | {P_MELT[a, b]:7.2f} {P_FREEZE[a, b]:9.2f} | "
          f"{dm[a, b]:+9.2f} {df[a, b]:+10.2f} | {dm[a, b] + df[a, b]:+8.2f} {r:16.2f}")
print(f"  {'box':>7s} | {P_MELT.mean():7.2f} {P_FREEZE.mean():9.2f} | "
      f"{dm.mean():+9.2f} {df.mean():+10.2f} | {dm.mean() + df.mean():+8.2f} "
      f"{abs(df.mean()) / abs(dm.mean()):16.2f}")

print("\nVERDICT")
r = abs(df.mean()) / abs(dm.mean())
print(f"  the freeze year's energy excursion is {r:.2f}x the melt year's in the box mean, and")
print(f"  {abs(df + dm).max():.2f} W/m2 is the largest cell-wise residual against "
      f"{0.5 * (abs(df) + abs(dm)).max():.2f} W/m2 of excursion.")
print("  The experiment is symmetric in the mixing weight and only approximately so in the surface")
print("  energy, and BOTH the amplitude and the rate results have to carry that factor. An earlier")
print("  version of this line exempted the amplitude, on the grounds that an amplitude compares two")
print("  equilibria rather than two forcings; each of those equilibria is a response TO one of these")
print("  forcings, so it does not. What the factor cannot do is account for the response asymmetry:")
print(f"  the forcing differs between the two years by {100 * (r - 1):+.0f}% in energy and the")
print("  responses differ by a factor of about four, so the asymmetry is the closure's.")
print("\nBOX_CYCLE_ENERGY_SYMMETRY_DONE")
