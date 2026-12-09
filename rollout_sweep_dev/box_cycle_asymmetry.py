"""MELT/FREEZE ASYMMETRY measured inside box_cycle_multicell.py's own run.

What makes this box able to say anything about asymmetry at all is a property of how its forcing
was built, and the property is checked here rather than assumed. The melt year and the freeze year
are p = 1 - CONTRAST*u and p = CONTRAST*u with the SAME u, so cell by cell

    p_melt + p_freeze = 1,

that is, the two forcings are exact reflections of each other about the midpoint state p = 1/2,
in every one of the six fields at once, because every field is the same convex combination of the
same two observed endpoints. The box is also started from a uniform SIC, the same state for both
phases. So each cell is given an equal and opposite excursion of its forcing from one common
starting state, and a difference between the size of its two responses is the model's own
asymmetry rather than an asymmetry of the experiment.

THE CONVERSE DOES NOT HOLD, and this file reported it as though it did until 2026-12-09. The
amplitudes here are displacements from SIC_INIT, and SIC_INIT is a number this experiment chose. It
is NOT the state the two forcings are reflections about: that state is the equilibrium under the
midpoint forcing p = 1/2, and box_response_curve.py measures it at SIC 0.6028, a tenth of the scale
away from the 0.5 start. Measured from the attractor instead, the same model moves 2.29x as far on
the melt side as on the freeze side at the displacement this experiment uses, and 3.31x or 5.82x if
the percentile cut defining the endpoints is widened. So dF + dM = 0 here does not mean the model
is symmetric; it means two offsets cancelled, and that file's DECOMPOSITION section shows the two
steps -- the spatial average over a curved response, then the neighbour coupling -- that do the
cancelling, each of them 0.01 to 0.09 in SIC against a residual quoted at 0.0004. Read dF + dM as a
property of this experiment's start, contrast and spatial pattern. The model's amplitude asymmetry
is on the response curve, not here.

Three quantities, and what each can and cannot say.

  AMPLITUDE   dF = SIC(freeze equilibrium) - SIC(start) and dM = SIC(melt equilibrium) - SIC(start).
              Under a symmetric response dF = -dM, so dF + dM is the asymmetry in concentration
              units and |dF| / |dM| is it as a ratio. Reported per cell and for the box.
  RATE        the 1/e time of each approach, in days. The two branches reach their equilibria at
              different speeds even where the amplitudes match, and the rate is the part a seasonal
              cycle actually samples: a real melt season is about 100 days, not 365.
  REGIME      both of the above against the cell's own u, because the asymmetry is not a constant.
              The cells differ in how far their forcing moves, and u orders them.

WHAT THIS DOES NOT ESTABLISH, and it is the whole reason this file is separate from a claim. A box
has no truth in it. These numbers say what asymmetry the model HAS; they cannot say whether it is
the asymmetry nature has, because nothing here is compared to data. The comparison that can is
box_emulation_v3.py, which inverts each branch through its own energy closure -- lateral growth
for freeze, surface melt for melt -- and gets an equivalent thickness that can be held against a
physical one. Read this file as a characterisation, not as a verification.

Usage: box_cycle_asymmetry.py [set_name]      default s64wtghw
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import central_pack_rollout as C

SET = sys.argv[1] if len(sys.argv) > 1 else "s64wtghw"
Z = np.load(C.ROOT / "report_figures" / "box_cycle_multicell.npz")
N, PB = int(Z["n"]), int(Z["phase_blocks"])
DAY = 5.0
S0 = float(Z["sic_init"])
U, P_MELT, P_FREEZE = Z["u"], Z["p_melt"], Z["p_freeze"]
FIELDS = [str(f) for f in Z["forcing_fields"]]
COLD, WARM = Z["cold"], Z["warm"]

print(f"SET={SET}   {N}x{N} box   {PB} blocks ({PB * DAY:.0f} days) per phase   "
      f"common start SIC = {S0:g}\n")

# --- the property the whole measurement rests on -------------------------------------------------
mirror = P_MELT + P_FREEZE
print("FORCING MIRROR CHECK, the premise rather than a result:")
print(f"  max |p_melt + p_freeze - 1| over the box = {np.abs(mirror - 1.0).max():.2e}")
print("  so the two years are equal and opposite excursions about p = 0.5, cell by cell,")
print("  in all six fields at once. The midpoint state each cell is reflected about is:")
mid = 0.5 * (COLD + WARM)
print("    " + "   ".join(f"{k}={mid[i]:.2f}" for i, k in enumerate(FIELDS)))
# the per-cell excursion in physical units, for the two fields a reader will want to see
span = WARM - COLD
for nm in ("tas", "rsds"):
    i = FIELDS.index(nm)
    exc = np.abs(P_MELT - 0.5) * span[i]
    print(f"  excursion in {nm}: {exc.min():.2f} to {exc.max():.2f} "
          f"{'K' if nm.startswith('t') else 'W/m2'} either side of the midpoint")

# --- the two equilibria, from the phase that ENDS in each one ------------------------------------
F_freeze = Z[f"{SET}|melt-freeze|on"][-1]        # freeze applied second
F_melt = Z[f"{SET}|freeze-melt|on"][-1]          # melt applied second
dF, dM = F_freeze - S0, F_melt - S0

print("\nAMPLITUDE: the two responses to equal and opposite forcing, from the same start")
print(f"  {'cell u':>7s} | {'freeze dF':>10s} {'melt dM':>9s} | {'dF + dM':>8s} "
      f"{'|dF|/|dM|':>10s}")
order = np.argsort(U.ravel())
for idx in order:
    a, b = divmod(int(idx), N)
    u, x, y = U[a, b], dF[a, b], dM[a, b]
    r = abs(x) / abs(y) if abs(y) > 1e-6 else np.inf
    print(f"  {u:7.3f} | {x:+10.4f} {y:+9.4f} | {x + y:+8.4f} "
          f"{r:10.2f}" if np.isfinite(r) else
          f"  {u:7.3f} | {x:+10.4f} {y:+9.4f} | {x + y:+8.4f} {'inf':>10s}")
print(f"  {'box':>7s} | {dF.mean():+10.4f} {dM.mean():+9.4f} | {dF.mean() + dM.mean():+8.4f} "
      f"{abs(dF.mean()) / abs(dM.mean()):10.2f}")
print(f"  a symmetric response would give dF + dM = 0 and a ratio of 1.00 in every row -- but see")
print(f"  the docstring: these are displacements from the chosen START, not from the state the two")
print(f"  forcings reflect about, so a row at 1.00 is NOT evidence that the model is symmetric.")
print(f"  box_response_curve.py measures that state and the response about it.")
# two things the per-cell table shows that the box mean hides
grow = dM > 0
_tas = COLD[FIELDS.index("tas")] + P_MELT.min() * (WARM - COLD)[FIELDS.index("tas")]
if grow.any():
    print(f"\n  {int(grow.sum())} of {dM.size} cells GAIN ice during the MELT year (up to "
          f"{dM.max():+.4f}), so for them the name is wrong and the box mean mixes two signs. "
          f"The coldest\n  cell's melt-year forcing is p = {P_MELT.min():.2f}, tas = {_tas:.1f} K, "
          f"below freezing. Lower FORCING_CONTRAST until this line disappears.")
else:
    print(f"\n  every cell loses ice in the melt year (the weakest is {dM.max():+.4f}), so the "
          f"melt branch is\n  one-signed and the box mean is a mean of like things. The coldest "
          f"cell's melt-year forcing is\n  p = {P_MELT.min():.2f}, tas = {_tas:.1f} K.")
print(f"  Where dM is near zero the RATIO is meaningless -- it is a division by a number that")
print(f"  carries no signal. {int((np.abs(dM) < 0.05).sum())} cells have |dM| < 0.05; read dF + dM")
print(f"  for those and the box row for a single number.")

# --- rate ----------------------------------------------------------------------------------------
def efold(series, start, end):
    """Days until the trajectory has closed 1 - 1/e of the distance from start to end."""
    target = end - (end - start) / np.e
    for i, v in enumerate(series):
        if (v >= target) if end > start else (v <= target):
            return (i + 1) * DAY
    return np.nan


print("\nRATE: how fast each branch gets there, from the same start")
print(f"  {'branch':>8s} | {'equilibrium':>12s} {'displacement':>13s} {'1/e time':>10s}")
rows = []
for lab, key, pi in (("melt", f"{SET}|melt-freeze|on", 0), ("freeze", f"{SET}|freeze-melt|on", 0)):
    traj = Z[key][:PB].reshape(PB, -1).mean(1)
    eq = traj[-10:].mean()
    t = efold(traj, S0, eq)
    rows.append((lab, eq, eq - S0, t))
    print(f"  {lab:>8s} | {eq:12.4f} {eq - S0:+13.4f} {t:9.0f} d")
(_, eqm, dm, tm), (_, eqf, df_, tf) = rows
print(f"  the freeze branch moves {abs(df_) / abs(dm):.2f}x as far and takes "
      f"{tf / tm:.2f}x as long, so the mean RATE ratio is "
      f"{(abs(df_) / tf) / (abs(dm) / tm):.2f}")

# --- regime --------------------------------------------------------------------------------------
print("\nREGIME: the asymmetry is not one number, it orders by how far the cell's forcing moves")
u_flat, s_flat = U.ravel(), (dF + dM).ravel()
print(f"  corr(u, dF + dM) = {np.corrcoef(u_flat, s_flat)[0, 1]:+.3f}   "
      f"(u = 0 is the cell whose forcing swings furthest)")
lo, hi = u_flat < np.median(u_flat), u_flat >= np.median(u_flat)
print(f"  cells with the LARGER swing (u below median): dF + dM = {s_flat[lo].mean():+.4f}")
print(f"  cells with the smaller swing (u above median): dF + dM = {s_flat[hi].mean():+.4f}")
print("\nBOX_CYCLE_ASYMMETRY_DONE")
