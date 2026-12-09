"""The PAPER figure for box_response_curve.py: where the forced cycle's amplitudes come from.

Three panels, and each answers one question the cycle experiment on its own could not.

  (a) the equilibrium concentration as a function of the forcing, for three endpoint cuts. This is
      the object the asymmetry is a property of, and it carries the two things the cycle's own
      measure gets wrong: the state the two forcings are reflections about is not the cycle's
      start, and the response about that state is not symmetric.
  (b) the asymmetry as a ratio, against the size of the forcing excursion, so a reader can see that
      it is nowhere 1 and that it depends on which percentile cut defines the endpoints.
  (c) how the cycle's ratio of 1.00 is assembled from a response that is not symmetric: the spatial
      average over a curved response carries it past 1 and the neighbour coupling brings it back.

Everything is read from the npz box_response_curve.py saved, including the four-stage decomposition,
so the figure cannot disagree with the log. Nothing is recomputed from a second integration.

Usage: plot_box_response_curve.py
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as _fm
from matplotlib.gridspec import GridSpec

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import central_pack_rollout as C

Z = np.load(C.ROOT / "report_figures" / "box_response_curve.npz")
P = Z["p"]
PCTS = [float(x) for x in Z["pcts"]]
I50 = int(np.argmin(np.abs(P - 0.5)))
EQ = {pct: Z[f"eq_from0|{pct:g}"] for pct in PCTS}
EQ1 = {pct: Z[f"eq_from1|{pct:g}"] for pct in PCTS}
START = float(Z["decomp_start"]) if "decomp_start" in Z.files else 0.5   # the SPUN-UP state
DS = (0.10, 0.20, 0.30, 0.40, 0.50)
D_CYCLE = 0.30                                 # the cycle experiment's own box-mean displacement

# the three cuts are an ORDERED set -- 5 per cent is the widest span and 30 the narrowest -- so they
# get one neutral ramp light to dark rather than three hues, which leaves the two hues in the figure
# for the only categorical thing in it: the melt side and the freeze side.
RAMP = {5.0: "#1c1c1c", 15.0: "#6e6e6e", 30.0: "#a9a9a9"}
DASH = {5.0: "solid", 15.0: (0, (5, 2)), 30.0: (0, (1.6, 1.8))}
CM, CF = "#c0532a", "#2a6f9e"                  # melt, freeze -- as in the cycle figure

try:
    _fm.findfont("Times New Roman", fallback_to_default=False)
    _FACE = ["Times New Roman"]
except Exception:
    _FACE = ["Times New Roman", "Nimbus Roman", "Liberation Serif", "DejaVu Serif"]
    print("Times New Roman not installed; falling back to the first available of "
          + ", ".join(_FACE[1:]))
plt.rcParams.update({"font.family": "serif", "font.serif": _FACE, "mathtext.fontset": "stix",
                     "font.size": 9, "axes.linewidth": 0.8, "xtick.major.width": 0.8,
                     "ytick.major.width": 0.8, "axes.labelsize": 9, "legend.fontsize": 8.2})

# the geometry and the type scale are plot_box_cycle_paper.py's, unchanged, so the two box figures
# sit in the paper as one system: same canvas, same margins, same title and annotation sizes, and
# the same five-column GridSpec with two spacer columns, because one wspace cannot give the two
# gaps the different widths they need -- (a) and (b) are separated by (b)'s axis label and ticks,
# (c) carries neither on its left.
fig = plt.figure(figsize=(11.2, 3.5), dpi=200)
gs = GridSpec(1, 5, figure=fig, width_ratios=[1.0, 0.175, 0.74, 0.115, 1.0], wspace=0.0,
              left=0.052, right=0.985, top=0.885, bottom=0.165)

# ---- (a) the response curve --------------------------------------------------------------------
axA = fig.add_subplot(gs[0, 0])
# no line at the seed concentration: the cycle does not start there, it starts at the equilibrium
# under the centre forcing, which is the open circle on each curve
axA.annotate("where the cycle's spin-up settles, and\nwhat both its years are measured from",
             xy=(0.5, EQ[PCTS[0]][I50]), xytext=(0.035, 0.345), fontsize=7.6, color="0.4",
             va="center", arrowprops=dict(arrowstyle="-", color="0.55", lw=0.7, shrinkA=2,
                                          shrinkB=4))
for pct in PCTS:
    axA.plot(P, EQ[pct], color=RAMP[pct], lw=1.6, ls=DASH[pct], zorder=3,
             label=f"coldest/warmest {pct:g}%")
    axA.plot([0.5], [EQ[pct][I50]], marker="o", ms=4.6, mfc="white", mec=RAMP[pct], mew=1.2,
             zorder=5)
# the two displacements, on the widest cut, at the excursion the cycle actually uses
pct0 = PCTS[0]
eq0 = EQ[pct0]
e50 = eq0[I50]
for d, c, side in ((+D_CYCLE, CM, "melt"), (-D_CYCLE, CF, "freeze")):
    i = int(np.argmin(np.abs(P - (0.5 + d))))
    axA.annotate("", xy=(P[i], eq0[i]), xytext=(P[i], e50), zorder=6,
                 arrowprops=dict(arrowstyle="<->", color=c, lw=1.1, shrinkA=0, shrinkB=0))
    axA.plot([0.5, P[i]], [e50, e50], color=c, lw=0.7, ls=(0, (2, 2)), zorder=2)
    va = "top" if d > 0 else "bottom"
    axA.text(P[i] + (0.022 if d > 0 else -0.022), 0.5 * (e50 + eq0[i]),
             f"{eq0[i] - e50:+.3f}", color=c, fontsize=8.0, ha="left" if d > 0 else "right",
             va="center")
axA.text(0.50, 0.015, f"the melt side moves {abs(eq0[int(np.argmin(np.abs(P - 0.8)))] - e50) / abs(eq0[int(np.argmin(np.abs(P - 0.2)))] - e50):.2f}$\\times$\n"
                      f"as far, measured from the open circle", ha="center", va="bottom", fontsize=7.6,
         color="0.2")
# the one point on these segments where the two starts disagree
gaps = {pct: np.abs(EQ1[pct] - EQ[pct]) for pct in PCTS}
pb = max(PCTS, key=lambda q: gaps[q].max())
ib = int(gaps[pb].argmax())
if gaps[pb][ib] > 0.01:
    axA.plot([P[ib]], [EQ1[pb][ib]], marker="^", ms=4.2, mfc="none", mec="#8d3b72", mew=1.1,
             zorder=6)
    axA.annotate(f"two equilibria at $p$ = {P[ib]:.2f}\n(gap {gaps[pb][ib]:.4f})",
                 xy=(P[ib], EQ1[pb][ib]), xytext=(0.30, 0.985), fontsize=7.6, color="#8d3b72",
                 va="top", arrowprops=dict(arrowstyle="-", color="#8d3b72", lw=0.7, shrinkA=0,
                                           shrinkB=2))
axA.set_xlim(0, 1); axA.set_ylim(0, 1)
axA.set_xlabel("mixing weight  $p$      (0 = the cold state, 1 = the warm state)")
axA.set_ylabel("equilibrium concentration")
axA.set_title("(a)  the response to a steady forcing", loc="left", fontsize=9.5)
axA.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.015, 0.075), handlelength=2.4)
axA.grid(alpha=0.22, lw=0.6); axA.set_axisbelow(True)

# ---- (b) the asymmetry as a ratio --------------------------------------------------------------
axB = fig.add_subplot(gs[0, 2])
axB.axhline(1.0, color="0.45", lw=0.9, zorder=2)
axB.text(0.505, 1.14, "a symmetric response", fontsize=7.6, color="0.35", ha="right")
for pct in PCTS:
    r = []
    for d in DS:
        ia = int(np.argmin(np.abs(P - (0.5 - d))))
        ib_ = int(np.argmin(np.abs(P - (0.5 + d))))
        r.append(abs(EQ[pct][ib_] - EQ[pct][I50]) / abs(EQ[pct][ia] - EQ[pct][I50]))
    axB.plot(DS, r, color=RAMP[pct], lw=1.6, ls=DASH[pct], marker="o", ms=3.6, zorder=3)
    axB.text(DS[-1] + 0.012, r[-1], f"{pct:g}%", color=RAMP[pct], fontsize=8.2, va="center")
# the cycle's cells do not share one excursion: d runs from delta(1-c) to delta across the box
axB.axvspan(0.18, 0.30, color=CM, alpha=0.11, lw=0, zorder=1)
axB.text(0.175, 0.30, "the cycle's\ncells", color=CM, fontsize=7.6, ha="right", va="bottom")
axB.set_xlim(0.055, 0.565); axB.set_ylim(0, 6.2)
axB.set_xticks([0.1, 0.2, 0.3, 0.4, 0.5])
axB.set_xlabel("excursion  $d$  either side of  $p$ = 0.5")
axB.set_ylabel("melt displacement / freeze displacement")
axB.set_title("(b)  and how asymmetric", loc="left", fontsize=9.5)
axB.grid(alpha=0.22, lw=0.6); axB.set_axisbelow(True)

# ---- (c) the decomposition ---------------------------------------------------------------------
axC = fig.add_subplot(gs[0, 4])
LAB = [str(s) for s in Z["decomp_labels"]]
MELT, FREEZE = Z["decomp_melt"], Z["decomp_freeze"]
SHORT = ["the curve at the box-mean forcing",
         "the curve, cell by cell  (predicted)",
         "the box, neighbours off  (measured)",
         "the box, neighbours on  (measured)"]
y = np.arange(len(LAB))[::-1]
axC.axvline(START, color="0.45", lw=0.9, zorder=2)
axC.text(START + 0.014, y[0] + 0.62, "the spun-up start", fontsize=7.6, color="0.35",
         va="center")
for k, (em, ef) in enumerate(zip(MELT, FREEZE)):
    yy = y[k]
    axC.plot([em, ef], [yy, yy], color="0.75", lw=0.9, zorder=2)
    axC.plot([em, START], [yy + 0.17] * 2, color=CM, lw=3.2, solid_capstyle="butt", zorder=3)
    axC.plot([START, ef], [yy - 0.17] * 2, color=CF, lw=3.2, solid_capstyle="butt", zorder=3)
    axC.plot([em], [yy], marker="o", ms=5.0, mfc=CM, mec="white", mew=0.8, zorder=4)
    axC.plot([ef], [yy], marker="o", ms=5.0, mfc=CF, mec="white", mew=0.8, zorder=4)
    rat = abs(ef - START) / abs(em - START)
    axC.text(0.995, yy, f"{rat:.2f}", fontsize=8.6, va="center", ha="right",
             color="0.15" if abs(rat - 1) > 0.02 else "#1d6b3f")
axC.text(0.995, y[0] + 0.62, "|$\\Delta$F| / |$\\Delta$M|", fontsize=7.6, va="center",
         ha="right", color="0.3")
for k, s in enumerate(SHORT):
    axC.text(0.012, y[k] + 0.345, s, fontsize=7.6, color="0.25", va="center", ha="left")
axC.text(MELT[-1] - 0.022, y[-1] - 0.34, "melt", color=CM, fontsize=8.2, ha="left", va="center")
axC.text(FREEZE[-1] + 0.022, y[-1] - 0.34, "freeze", color=CF, fontsize=8.2, ha="right",
         va="center")
axC.set_yticks([])
axC.set_ylim(y[-1] - 0.56, y[0] + 0.80)
axC.set_xlim(0, 1); axC.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
axC.set_xlabel("concentration after a year of that forcing")
axC.set_title("(c)  the box against the curve", loc="left", fontsize=9.5)
axC.grid(alpha=0.22, lw=0.6, axis="x"); axC.set_axisbelow(True)

for ext, out_dir in (("png", C.ROOT / "report_figures"), ("pdf", C.ROOT / "paper" / "figures")):
    out = out_dir / f"box_response_curve.{ext}"
    fig.savefig(out, dpi=300 if ext == "png" else None, bbox_inches="tight")
    print(f"saved {out}")
print("PLOT_BOX_RESPONSE_CURVE_DONE")
