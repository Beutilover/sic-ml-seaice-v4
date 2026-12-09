"""The figure for box_cycle_multicell.py, drawn from the npz that run saved.

Nothing is recomputed from a second integration: the per-block fields are read back and the three
scalar series are reductions of them, so the picture and the log describe the same run. The
curvature column is the one quantity not stored per block, and it is rebuilt here by handing the
saved field back to the same builder the run used, with the same meridional tiling.

Usage: plot_box_cycle_multicell.py [set_name]     default s64wtghw
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import central_pack_rollout as C

SET = sys.argv[1] if len(sys.argv) > 1 else "s64wtghw"
Z = np.load(C.ROOT / "report_figures" / "box_cycle_multicell.npz")
N, PB = int(Z["n"]), int(Z["phase_blocks"])
LAT, GRID, CONTRAST = float(Z["lat"]), int(Z["grid"]), float(Z["contrast"])
CROSS = C.cross_lap_2deg if GRID == 2 else C.cross_lap
LATS = np.full(3 * N, LAT)

# one hue per ORDER, line style per neighbour state, so identity is never colour alone
COL = {("melt", "freeze"): "#1b6ca8", ("freeze", "melt"): "#c6562b"}
LBL = {("melt", "freeze"): "melt → freeze", ("freeze", "melt"): "freeze → melt"}
ORDERS = [("melt", "freeze"), ("freeze", "melt")]


def series(order, state):
    f = Z[f"{SET}|{order[0]}-{order[1]}|{state}"]
    mean = f.reshape(len(f), -1).mean(1)
    spread = f.reshape(len(f), -1).std(1)
    curv = np.array([np.abs(CROSS(np.tile(b, (3, 1)).astype(np.float32), LATS)[N:2 * N, :, 2]).mean()
                     for b in f])
    return f, mean, spread, curv


fig = plt.figure(figsize=(13.5, 7.4), dpi=150)
gs = GridSpec(2, 3, figure=fig, height_ratios=[1.15, 1.0], hspace=0.42, wspace=0.28,
              left=0.062, right=0.985, top=0.885, bottom=0.085)
fig.suptitle(f"{N}×{N} biperiodic box, {GRID}° grid at {LAT:.0f}°N, "
             f"{SET}:  one year of constant melt forcing and one of freeze, in both orders "
             f"(forcing contrast {CONTRAST:g})", fontsize=11, y=0.965)

axA, axB, axC = (fig.add_subplot(gs[0, i]) for i in range(3))
for ax in (axA, axB, axC):
    ax.axvspan(0, PB, color="0.93", zorder=0)
    ax.axvline(PB, color="0.55", lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax.set_xlabel("5-day block")
    ax.set_xlim(0, 2 * PB)
    ax.grid(alpha=0.25, lw=0.6)
    ax.set_axisbelow(True)

for order in ORDERS:
    _, mean, spread, curv = series(order, "on")
    _, mean0, spread0, _ = series(order, "off")
    x = np.arange(1, len(mean) + 1)
    axA.plot(x, mean, color=COL[order], lw=1.8, label=LBL[order])
    axB.plot(x, spread, color=COL[order], lw=1.8, label=f"{LBL[order]}, neighbours on")
    axB.plot(x, spread0, color=COL[order], lw=1.3, ls=(0, (3, 2)),
             label=f"{LBL[order]}, columns zeroed")
    axC.plot(x, curv, color=COL[order], lw=1.8, label=LBL[order])

axA.set_title("box-mean concentration", fontsize=10)
axA.set_ylabel("mean SIC")
axA.set_ylim(0, 1)
axA.legend(frameon=False, fontsize=8.5, loc="center right")
axA.annotate("the two orders reach the same level\nunder the same forcing", xy=(0.5, 0.06),
             xycoords="axes fraction", fontsize=8, color="0.3")

axB.set_title("spread across cells, solid = neighbours on, dashed = columns zeroed", fontsize=9.5)
axB.set_ylabel("std of SIC over the 25 cells")
axB.set_ylim(0, 0.33)
axB.legend(frameon=False, fontsize=7.4, loc="lower right", ncol=1)
axB.annotate("dashed sits above solid in both phases:\nthe neighbour columns damp the contrast",
             xy=(0.03, 0.86), xycoords="axes fraction", fontsize=8, color="0.3", va="top")

axC.set_title("the curvature column stays live", fontsize=10)
axC.set_ylabel("mean |curvature column|")
axC.set_ylim(bottom=0)
axC.legend(frameon=False, fontsize=8.5, loc="center right")
axC.set_ylim(0, 0.21)
axC.annotate("never returns to zero, which is what\nthe spatially varying forcing buys",
             xy=(0.03, 0.06), xycoords="axes fraction", fontsize=8, color="0.3")

maps = [("forcing weight  p   (1 = the warm state)", np.stack([Z["p_melt"], Z["p_freeze"]]),
         "RdYlBu_r", (0.0, 1.0)),
        ("melt equilibrium  SIC", series(("freeze", "melt"), "on")[0][-1], "Blues", (0, 1)),
        ("freeze equilibrium  SIC", series(("melt", "freeze"), "on")[0][-1], "Blues", (0, 1))]
CAPS = ["upper half: melt year.  lower half: freeze year, the mirrored pattern",
        "warmest cells are the box centre, and they melt out",
        "coldest cells are the box centre, and they hold the most ice"]
for i, (title, M, cmap, lim) in enumerate(maps):
    ax = fig.add_subplot(gs[1, i])
    vmin, vmax = lim if lim else (float(M.min()), float(M.max()))
    im = ax.imshow(M if M.ndim == 2 else np.concatenate([M[0], M[1]], axis=0),
                   cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest",
                   aspect="auto" if M.ndim == 3 else "equal")
    ax.set_title(title, fontsize=10)
    ax.set_xticks(range(M.shape[1])); ax.set_yticks(range(M.shape[0]))
    ax.set_xticklabels([]); ax.set_yticklabels([])
    if M.ndim == 3:                      # the two forcing patterns stacked for one panel
        M = np.concatenate([M[0], M[1]], axis=0)
        im.set_data(M)
        ax.set_xticks(range(M.shape[1])); ax.set_yticks(range(M.shape[0]))
        ax.set_xticklabels([]); ax.set_yticklabels([])
        ax.axhline(N - 0.5, color="0.15", lw=1.4)
    for a in range(M.shape[0]):
        for b in range(M.shape[1]):
            v = M[a, b]
            ax.text(b, a, f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if (v - vmin) / max(vmax - vmin, 1e-9) > 0.6 else "0.15")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03).ax.tick_params(labelsize=7.5)
    ax.set_xlabel(CAPS[i], fontsize=7.8, color="0.35")

OUT = C.ROOT / "report_figures" / "box_cycle_multicell.png"
fig.savefig(OUT, dpi=150)
print(f"saved {OUT}")
for order in ORDERS:
    _, mean, spread, curv = series(order, "on")
    _, _, spread0, _ = series(order, "off")
    print(f"  {LBL[order]:>14s}  end p1 mean {mean[PB-1]:.4f} spread {spread[PB-1]:.4f}"
          f" (control {spread0[PB-1]:.4f})   end p2 mean {mean[-1]:.4f} spread {spread[-1]:.4f}"
          f" (control {spread0[-1]:.4f})   |curv| final {curv[-1]:.5f}")
print("PLOT_BOX_CYCLE_MULTICELL_DONE")
