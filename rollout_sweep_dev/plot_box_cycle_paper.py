"""The PAPER figure for box_cycle_multicell.py: three panels of equal size, no diagnostics.

plot_box_cycle_multicell.py is the working figure and keeps the control curves, the curvature
series and the annotations. This one is for the paper: the trajectory, how the forcing is applied,
and where the box ends up. Time is in days, which is what a reader has an intuition for.

Everything is read back from the npz box_cycle_multicell.py wrote -- including the initial state
and the two forcing endpoints -- so no number here is hardcoded and the figure and the log cannot
describe different runs.

Usage: plot_box_cycle_paper.py [set_name]     default s64wtghw
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as _fm
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import central_pack_rollout as C

SET = sys.argv[1] if len(sys.argv) > 1 else "s64wtghw"
Z = np.load(C.ROOT / "report_figures" / "box_cycle_multicell.npz")
N, PB = int(Z["n"]), int(Z["phase_blocks"])
LAT, GRID, CONTRAST = float(Z["lat"]), int(Z["grid"]), float(Z["contrast"])
SIC_INIT = float(Z["sic_init"])
DAY = 5.0
P_MELT, P_FREEZE = Z["p_melt"], Z["p_freeze"]
# the forcing the two years are reflections about, solved so that its own equilibrium is the state
# the box starts from. It is the whole point of the design and so it is drawn, not just described.
CENTER = float(Z["center"]) if "center" in Z.files else 0.5
# the spin-up under the centre forcing: it is what makes SIC_INIT the state the two years are
# excursions about, so it is drawn rather than asserted in a caption
SPIN = Z["spinup"] if "spinup" in Z.files else None
SEED = float(Z["sic_seed"]) if "sic_seed" in Z.files else SIC_INIT
FIELDS = [str(f) for f in Z["forcing_fields"]]
COLD, WARM = Z["cold"], Z["warm"]
UNIT = {"tas": "K", "tos": "K", "tdps": "K", "rsds": "W m$^{-2}$", "rld": "W m$^{-2}$",
        "wind": "m s$^{-1}$"}
# the CMIP/ERA5 short names the rest of this project uses, not invented symbols. `wind` is this
# project's own key for the surface wind speed, whose standard short name is sfcwind.
SHOW = {k: ("sfcwind" if k == "wind" else k) for k in
        ("tas", "rsds", "rld", "tdps", "wind", "tos")}

ORDERS = [("melt", "freeze"), ("freeze", "melt")]
CM, CF = "#c0532a", "#2a6f9e"                      # melt year, freeze year
# coloured by the year that comes FIRST, not by the one it ends in: (b) colours the melt year
# orange and the freeze year blue, and a figure in which one colour means two different phases in
# two panels is a figure that has to be decoded twice
COL = {("melt", "freeze"): CM, ("freeze", "melt"): CF}
LBL = {("melt", "freeze"): "melt year first", ("freeze", "melt"): "freeze year first"}
field = lambda o: Z[f"{SET}|{o[0]}-{o[1]}|on"]

# Times New Roman, resolved rather than assumed: matplotlib falls back SILENTLY to DejaVu Sans
# when a family is missing, which gives a figure that looks fine and is in the wrong face. This
# does not hard-fail -- the file has to run on a machine that has no Microsoft fonts -- but it
# says out loud which face it actually got, so a wrong one cannot pass unnoticed.
try:
    _fm.findfont("Times New Roman", fallback_to_default=False)
    _FACE = ["Times New Roman"]
except Exception:
    _FACE = ["Times New Roman", "Nimbus Roman", "Liberation Serif", "DejaVu Serif"]
    print("Times New Roman not installed; falling back to the first available of "
          + ", ".join(_FACE[1:]))
plt.rcParams.update({"font.family": "serif", "font.serif": _FACE,
                     "mathtext.fontset": "stix",
                     "font.size": 9, "axes.linewidth": 0.8, "xtick.major.width": 0.8,
                     "ytick.major.width": 0.8, "axes.labelsize": 9, "legend.fontsize": 8.2})

fig = plt.figure(figsize=(11.2, 3.5), dpi=200)
# the third column is narrower on purpose: it holds two SQUARE maps whose width is set by the
# panel height, so an equal-width column would leave a gap between (b) and (c) rather than a
# bigger panel. The drawn boxes are the same size; the column is sized to them.
# five columns, two of them spacers, because GridSpec's wspace is one number for every gap and
# the two gaps here want different widths: (a) and (b) are separated by (b)'s y-axis label and its
# tick labels, (c) carries neither on its left side.
gs = GridSpec(1, 5, figure=fig, width_ratios=[1, 0.185, 1, 0.085, 0.32], wspace=0.0,
              left=0.052, right=0.985, top=0.885, bottom=0.165)
X0 = -len(SPIN) * 5.0 if SPIN is not None else 0.0
XT = ([X0, 0, 365, 730] if SPIN is not None else [0, 182, 365, 547, 730])

# ---- (a) the trajectory ----------------------------------------------------------------------
axA = fig.add_subplot(gs[0, 0])
axA.axvspan(0, PB * DAY, color="0.94", lw=0)
if SPIN is not None:
    axA.axvspan(X0, 0, color="0.88", lw=0)
    axA.plot(np.concatenate([[X0], X0 + (np.arange(len(SPIN)) + 1) * DAY]),
             np.concatenate([[SEED], SPIN]), color="0.35", lw=1.4)
    axA.text(X0 * 0.5, 0.045, "spin-up", ha="center", fontsize=7.6, color="0.45")
for o in ORDERS:
    f = field(o)
    m = f.reshape(len(f), -1).mean(1)
    # day 0 is the initial state, which both runs share; the first STEP is already at day 5, and
    # plotting from there made the two curves look as if they started from different states
    axA.plot(np.concatenate([[0.0], (np.arange(len(m)) + 1) * DAY]),
             np.concatenate([[SIC_INIT], m]), color=COL[o], lw=1.7, label=LBL[o])
# clip_on=False, or the marker sits on the spine at x = 0 and only half of it is drawn
axA.plot([0], [SIC_INIT], marker="o", ms=4.2, mfc="white", mec="0.25", mew=0.9, zorder=5,
         clip_on=False)
axA.annotate(f"both years start here, at SIC {SIC_INIT:.3f}:\nuniform, and the equilibrium of the\nforcing they are excursions about",
             xy=(0, SIC_INIT), xytext=(X0 + 14, 0.795), ha="left", va="center",
             fontsize=7.6, color="0.3",
             arrowprops=dict(arrowstyle="-", color="0.45", lw=0.7, shrinkA=0, shrinkB=3))
axA.set_xlim(X0, 2 * PB * DAY); axA.set_ylim(0, 1)
axA.set_xticks(XT)
axA.set_xlabel("day      (0 = the two years begin)" if SPIN is not None else "day")
axA.set_ylabel("box-mean concentration")
axA.set_title("(a)  trajectory", loc="left", fontsize=9.5)
axA.text(PB * DAY * 0.5, 0.045, "first year", ha="center", fontsize=7.6, color="0.45")
axA.text(PB * DAY * 1.5, 0.045, "second year", ha="center", fontsize=7.6, color="0.45")
# direct labels, not a legend box: with two curves a box has to sit somewhere, and in this panel
# every place it fits is on top of one of them
for o, dy, va in ((("melt", "freeze"), +0.035, "bottom"), (("freeze", "melt"), -0.035, "top")):
    f = field(o); m = f.reshape(len(f), -1).mean(1)
    axA.text(2 * PB * DAY - 12, m[-1] + dy, LBL[o], ha="right", va=va,
             fontsize=8.2, color=COL[o])
axA.grid(alpha=0.22, lw=0.6); axA.set_axisbelow(True)

# ---- (b) how the forcing is applied ------------------------------------------------------------
# The y axis is the MIXING WEIGHT, not a temperature, because the mixing weight is the whole of the
# forcing design: all six fields are the same convex combination of the same two observed states,
# so one dimensionless axis says what six axes would. Only one of the two schedules is drawn --
# they are the same two years in the opposite sequence.
axB = fig.add_subplot(gs[0, 2])
# Each year's block is FILLED WITH THE p COLOUR SCALE over its own range, and the y axis already
# is p, so the block and the little map beside it are the same scale and the block's height is
# literally the range of values in that map. That is the link the earlier version left to be
# guessed: a flat tinted rectangle beside a coloured map says nothing about which cell is where.
_grad = np.linspace(1, 0, 256).reshape(-1, 1)
MAPS = ((P_MELT, CM, "melt year", 0), (P_FREEZE, CF, "freeze year", 1))
for pp, c, lab, k in MAPS:
    x0, x1 = (0.0, PB * DAY) if k == 0 else (PB * DAY, 2 * PB * DAY)
    lo, hi = float(pp.min()), float(pp.max())
    axB.imshow(_grad * (hi - lo) + lo, cmap="RdYlBu_r", vmin=0, vmax=1, aspect="auto",
               extent=(x0, x1, lo, hi), alpha=0.85, zorder=1)
    axB.add_patch(plt.Rectangle((x0, lo), x1 - x0, hi - lo, fill=False, ec=c, lw=1.4, zorder=3))
    axB.text((x0 + x1) / 2, hi + 0.012 if k == 0 else lo - 0.012, lab, ha="center",
             va="bottom" if k == 0 else "top", fontsize=8.2, color=c, zorder=4)
    # the block's distance from the centre, which is the same number on both sides by construction
    axB.annotate("", xy=(x0 + 46, lo if k == 0 else hi), xytext=(x0 + 46, CENTER), zorder=4,
                 arrowprops=dict(arrowstyle="<->", color="0.25", lw=0.8, shrinkA=0, shrinkB=0))
    axB.text(x0 + 56, 0.5 * (CENTER + (lo if k == 0 else hi)),
             f"{abs((lo if k == 0 else hi) - CENTER):.2f}", ha="left", va="center",
             fontsize=6.6, color="0.25", zorder=4)
# the centre: a forcing, not a state, but the state it holds is the one the box starts from
axB.axhline(CENTER, color="0.35", lw=1.0, ls=(0, (5, 2.5)), zorder=2)
# below the line and in the first year's free band: the second year's upper half carries the freeze
# map and its leader, and a label laid across a leader is a label that has to be read twice
axB.text(196, CENTER + 0.014,
         f"$p_*$ = {CENTER:.3f}, the forcing the two years mirror;\n"
         f"its own equilibrium is the concentration they start from",
         ha="left", va="bottom", fontsize=6.8, color="0.3", zorder=4, linespacing=1.35)
axB.set_ylim(0.13, 0.93)
axB.set_yticks([0.2, 0.4, 0.6, 0.8])
# (b) covers only the two forced years, so it keeps its own ticks: (a)'s list starts in the spin-up
axB.set_xticks([0, 182, 365, 547, 730]); axB.set_xlabel("day")
axB.set_ylabel("mixing weight  $p$")
axB.set_title("(b)  forcing, melt year first", loc="left", fontsize=9.5)
axB.grid(alpha=0.22, lw=0.6); axB.set_axisbelow(True)
# each map sits against its OWN block, in the free half of its own year, on the same colour scale
for pp, c, lab, k in MAPS:
    pos = [0.055, 0.045, 0.19, 0.31] if k == 0 else [0.755, 0.625, 0.19, 0.31]
    # from the top (or bottom) of the map to the block it is the scale of, in that block's colour
    x_lead = (pos[0] + 0.5 * pos[2]) * 2 * PB * DAY
    y_map = axB.get_ylim()[0] + (pos[1] + (pos[3] if k == 0 else 0.0)) * (
        axB.get_ylim()[1] - axB.get_ylim()[0])
    y_blk = float(pp.min()) if k == 0 else float(pp.max())
    axB.annotate("", xy=(x_lead, y_blk), xytext=(x_lead, y_map), zorder=2,
                 arrowprops=dict(arrowstyle="-", color=c, lw=0.7, ls=(0, (2.5, 2)),
                                 shrinkA=3, shrinkB=1))
    a = axB.inset_axes(pos)
    a.imshow(pp, cmap="RdYlBu_r", vmin=0, vmax=1, interpolation="nearest")
    a.set_xticks([]); a.set_yticks([])
    for sp in a.spines.values():
        sp.set_linewidth(0.7); sp.set_edgecolor(c)
    a.set_title(f"$p$, {lab}", fontsize=6.4, pad=2.0, color=c)
# The six endpoint values are NOT printed in the panel any more: they need a block of text wide
# enough to run into the freeze-year rectangle, and a figure that has to be rearranged around its
# own annotation is telling you the annotation belongs in the caption.
axB.text(0.525, 0.800, "$p_{melt} + p_{freeze} = 2p_*$,\ncell by cell", transform=axB.transAxes,
         fontsize=7.0, va="center", ha="left", color="0.2", linespacing=1.4)


# ---- (c) where it ends up ----------------------------------------------------------------------
# Blues REVERSED: white is ice and blue is open water, which is how sea ice is drawn.
# stacked, not side by side: two squares across one panel width are half the panel height and
# read as a smaller panel than (a) and (b). Stacked they fill the height with square cells.
sub = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 4], hspace=0.38)
end_melt = field(("freeze", "melt"))[-1]
end_freeze = field(("melt", "freeze"))[-1]
axes_c = []
for j, (M, ttl) in enumerate(((end_melt, "after the melt year"),
                              (end_freeze, "after the freeze year"))):
    a = fig.add_subplot(sub[j, 0])
    im = a.imshow(M, cmap="Blues_r", vmin=0, vmax=1, interpolation="nearest")
    a.set_xticks([]); a.set_yticks([])
    a.set_xlabel(ttl, fontsize=8, labelpad=2)
    for q in range(N):
        for r in range(N):
            a.text(r, q, f"{M[q, r]:.2f}", ha="center", va="center", fontsize=6.0,
                   color="white" if M[q, r] < 0.35 else "0.2")
    axes_c.append(a)
    if j == 0:
        a.set_title("(c)  final concentration", loc="left", fontsize=9.5)
cb = fig.colorbar(im, ax=axes_c, fraction=0.075, pad=0.025, aspect=26)
cb.ax.tick_params(labelsize=7.2)
cb.set_label("SIC", fontsize=8)

# last, because the inset axes and the leader annotations added above can re-expand the view
axB.set_xlim(0, 2 * PB * DAY); axB.set_ylim(0.13, 0.93)
axA.set_xlim(X0, 2 * PB * DAY); axA.set_ylim(0, 1)

for ext, out_dir in (("png", C.ROOT / "report_figures"), ("pdf", C.ROOT / "paper" / "figures")):
    out = out_dir / f"box_cycle_multicell_paper.{ext}"
    fig.savefig(out, dpi=300 if ext == "png" else None, bbox_inches="tight")
    print(f"saved {out}")
print("PLOT_BOX_CYCLE_PAPER_DONE")
