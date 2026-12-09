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
COL = {("melt", "freeze"): CF, ("freeze", "melt"): CM}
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
XT = [0, 182, 365, 547, 730]

# ---- (a) the trajectory ----------------------------------------------------------------------
axA = fig.add_subplot(gs[0, 0])
axA.axvspan(0, PB * DAY, color="0.94", lw=0)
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
axA.annotate(f"both start at {SIC_INIT:g},\nuniform", xy=(0, SIC_INIT), xytext=(70, 0.38),
             fontsize=7.6, color="0.3",
             arrowprops=dict(arrowstyle="-", color="0.45", lw=0.7, shrinkA=0, shrinkB=3))
axA.set_xlim(0, 2 * PB * DAY); axA.set_ylim(0, 1)
axA.set_xticks(XT); axA.set_xlabel("day"); axA.set_ylabel("box-mean concentration")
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
    axB.text((x0 + x1) / 2, hi + 0.028, lab, ha="center", fontsize=8.2, color=c, zorder=4)
    axB.annotate("", xy=(x1 - 20, lo), xytext=(x1 - 20, hi), zorder=4,
                 arrowprops=dict(arrowstyle="<->", color="0.15", lw=0.8, shrinkA=0, shrinkB=0))
    axB.text(x1 - 28, (lo + hi) / 2, "the box's\nrange of $p$", ha="right", va="center",
             fontsize=6.6, color="0.15", zorder=4)
axB.set_xlim(0, 2 * PB * DAY); axB.set_ylim(-0.03, 1.30)
axB.set_yticks([0, 0.5, 1.0])
axB.set_xticks(XT); axB.set_xlabel("day")
axB.set_ylabel("mixing weight  $p$")
axB.set_title("(b)  forcing, melt year first", loc="left", fontsize=9.5)
axB.grid(alpha=0.22, lw=0.6); axB.set_axisbelow(True)
# each map sits against its OWN block, in the free half of its own year, on the same colour scale
for pp, c, lab, k in MAPS:
    pos = [0.055, 0.055, 0.20, 0.33] if k == 0 else [0.745, 0.585, 0.20, 0.33]
    a = axB.inset_axes(pos)
    a.imshow(pp, cmap="RdYlBu_r", vmin=0, vmax=1, interpolation="nearest")
    a.set_xticks([]); a.set_yticks([])
    for sp in a.spines.values():
        sp.set_linewidth(0.7); sp.set_edgecolor(c)
    a.set_title(f"$p$, {lab}", fontsize=6.4, pad=2.0, color=c)
# The six endpoint values are NOT printed in the panel any more: they need a block of text wide
# enough to run into the freeze-year rectangle, and a figure that has to be rearranged around its
# own annotation is telling you the annotation belongs in the caption.
axB.text(0.525, 0.465, "$p_{freeze} = 1 - p_{melt}$,\ncell by cell", transform=axB.transAxes,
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

for ext, out_dir in (("png", C.ROOT / "report_figures"), ("pdf", C.ROOT / "paper" / "figures")):
    out = out_dir / f"box_cycle_multicell_paper.{ext}"
    fig.savefig(out, dpi=300 if ext == "png" else None, bbox_inches="tight")
    print(f"saved {out}")
print("PLOT_BOX_CYCLE_PAPER_DONE")
