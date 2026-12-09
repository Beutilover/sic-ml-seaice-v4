"""
Does variance matching keep the central Arctic pack in a free 1-degree offline rollout?

This is the metric that diagnosed the problem in the first place, so it is the one that decides it:
over >=85N ocean points in the melt-season blocks, what fraction of the model's cells fall below
SIC 0.5 (ERA5 never does; the shipped weights put 0.04% there, the widened high band 1.49%).
The shrinkage table says whether the dynamic range came back; this says whether the pack survives.

Only the HIGH band differs between the candidates -- low and mid are the same *_highwide2
checkpoints throughout -- and the gate is held fixed at the highwide gate for every candidate, so
the comparison isolates the high band. A proper per-weight-set gate sweep comes after a winner is
picked, not before.

True-gradient cross convention and 1-degree grid, matching the offline replay these numbers came
from.

Usage: central_pack_rollout.py [set_name ...]
"""
import os as _os
from pathlib import Path as _Path
# Repository root, so this script runs from a clone. Set SIC_ROOT to override.
_ROOT = _Path(_os.environ.get("SIC_ROOT", _Path(__file__).resolve().parent.parent))
_FIG = _ROOT / "report_figures"
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import torch
import rollout_lib as R
import sic_pipeline_lib as L

ROOT = _ROOT
YEARS, SEED = [1990, 1991], 1989
LAT_MIN = 85.0

GATE_HIGHWIDE = dict(gate_low_center=0.11, gate_width=0.055, gate_high_center=0.65, gate_width_high=0.05)
GATE_NOSMOOTH = dict(gate_low_center=0.24, gate_width=0.085, gate_high_center=0.65, gate_width_high=0.01)

# name -> (low/mid suffix, high suffix, gate), or (low, mid, high, gate) when the mid band differs
SETS = {
    # mid-band growth-shortfall variants: low and HIGH are untouched highwide2 (user, 2026-09-30:
    # the high band should be the one with none of these operations applied)
    # the curvature column + damping penalty retrained on the highwide2 recipe, with its OWN swept
    # gate (gate_sweep_banded_v4.py hw2curvdamp100 north, TRAIN years): (0.20, 0.035, 0.65, 0.05),
    # TRAIN CORR 0.97333 against highwide2's 0.97144. The low gate moved a lot (0.11 -> 0.20), which
    # is exactly why a gate may never be carried over between weight sets.
    # same recipe with the curvature column bounded by tanh(c/0.5); its swept gate came out
    # IDENTICAL to the raw column's, and so did every in-distribution metric
    # magnitude-target variants: MID band retrained, low and high reused from hw2curvtanh100
    # its own swept gate: the low WIDTH moved 0.035 -> 0.05 once the mid band's curvature response
    # was strengthened, which is why a gate is re-swept for every weight set
    # [2026-10-11] "hw2curvtanh100statemono": mid and high retrained with the GLOBAL
    # state-contraction penalty, mean(relu(d eq / d c - 1)^2), at lambda 1 and 0.3. It keeps the
    # CONTROL'S OWN GATE deliberately: its swept optimum was (0.19, 0.01) but the VAL surface is
    # flat in the low width (0.97366 at 0.010 against 0.97336 at 0.035), so the 0.0003 is not worth
    # a near-discontinuous low gate, and an identical gate makes the comparison a pure weights
    # comparison. At that identical gate the new weights beat the old on VAL 1989-90: CORR 0.97336
    # against 0.96970, RMSE 0.08643 against 0.09198, yearly-min error -0.0037 against -0.0053.
    # [2026-10-12] statemono with the mid band also trained for self-consistency under a masked
    # thermodynamic input. Gate carried over pending its own sweep.
    "hw2curvtanh100selfdist": ("_hw2curvtanh100", "_hw2curvtanh100selfdist1",
                               "_hw2curvtanh100statemonog0.3",
                               dict(gate_low_center=0.20, gate_width=0.035,
                                    gate_high_center=0.65, gate_width_high=0.05)),
    # [2026-10-13] the adopted mid/high with the LOW band retrained on a cache that keeps the
    # SIC == 0 mass point, carrying its OWN swept gate (gate_sweep_zeroprop_north.log).
    "hw2curvtanh100zeroprop": ("_hw2curvtanh100zeroprop", "_hw2curvtanh100selfdist1",
                               "_hw2curvtanh100statemonog0.3",
                               dict(gate_low_center=0.15, gate_width=0.005,
                                    gate_high_center=0.65, gate_width_high=0.05)),
    # [2026-10-14] the adopted package with the HIGH band retrained on BOTH hemispheres. Listed so
    # the southern high gate can be tested through the normal chain; not adopted.
    # the adopted package with a SOUTH-ONLY high band. The north is untouched by construction.
    "hw2curvtanh100dist64": ("_hw2curvtanh100zeroprop", "_hw2curvtanh100selfdist1_dist64_l1",
                             "_hw2curvtanh100statemonog0.3",
                             dict(gate_low_center=0.20, gate_width=0.035,
                                  gate_high_center=0.65, gate_width_high=0.05)),
    # [2026-10-15] the adopted dist64 package with the curvature column replaced by the PHYSICAL
    # Laplacian, ((W-C)+(E-C))/2 + cos^2(lat) ((N-C)+(S-C))/2, all three bands retrained on it. Gate
    # re-swept from the adopted point; see gate_adopted_lap_*.log.
    # [2026-10-19] the shipped low+change-gate package with BOTH trainable bands swapped to their
    # tos-masked versions, to test whether relaxing the online tos ceiling is safe once the bands no
    # longer over-react to an out-of-envelope ocean. Not yet shipped.
    "hw2curvtanh100lap_mtos": ("_hw2curvtanh100zeroprop_lap", "_hw2curvtanh100selfdist1_dist64_l1_mtos_lap",
                               "_hw2curvtanh100statemonog0.3_sd1_mtos_lap",
                               dict(gate_low_center=0.20, gate_width=0.035,
                                    gate_high_center=0.65, gate_width_high=0.05)),
    "hw2curvtanh100lap_mtosmid": ("_hw2curvtanh100zeroprop_lap", "_hw2curvtanh100selfdist1_dist64_l1_mtos_lap",
                                  "_hw2curvtanh100statemonog0.3_lap",
                                  dict(gate_low_center=0.20, gate_width=0.035,
                                       gate_high_center=0.65, gate_width_high=0.05)),
    "hw2curvtanh100lap_mtoshigh": ("_hw2curvtanh100zeroprop_lap", "_hw2curvtanh100selfdist1_dist64_l1_lap",
                                   "_hw2curvtanh100statemonog0.3_sd1_mtos_lap",
                                   dict(gate_low_center=0.20, gate_width=0.035,
                                        gate_high_center=0.65, gate_width_high=0.05)),
    "hw2curvtanh100lap": ("_hw2curvtanh100zeroprop_lap", "_hw2curvtanh100selfdist1_dist64_l1_lap",
                          "_hw2curvtanh100statemonog0.3_lap",
                          dict(gate_low_center=0.20, gate_width=0.035,
                               gate_high_center=0.65, gate_width_high=0.05)),
    # the SHIPPED package. Its mid band is distilled from a teacher that carries the same
    # coherent-warming penalty the student does -- the penalty does not pass through distillation by
    # itself, so a student matched to an unpenalised teacher satisfies the inequality while the
    # operator it was matched to does not. Measured on the band's own validation rows, mean
    # relu(D)^2 per kelvin of coherent warming is 1.204e-05 for an unpenalised teacher against
    # 2.443e-07 for this one, and its student improves with it, 3.588e-07 to 2.757e-07. The input
    # statistics are accumulated in float64, and the high band drops the ocean temperature; low and
    # high are the previous set's own checkpoints, so only the mid band moved. The gate is this
    # set's own, re-swept on the TRAIN years, and it came out at the previous set's values.
    # [2026-11-28] "s64wtgh" is the SHIPPED set: s64wt with the two things the _s64 branch dropped.
    # `_s64` was applied to the 2026-11-19 recipe rather than to the 2026-11-22 one, so the low
    # band's TRAINED GATE HEAD (11-21) and the mid student's coherent-warming penalty (11-22) were
    # both lost from that line and from everything built on it. Here the low band is the gate-head
    # checkpoint and the mid STUDENT carries `warm100` as well as `mtas100`. The high band is
    # s64wt's own, unchanged.
    # [2026-12-04 CORRECTION] the sentence that used to end the paragraph above -- "as well as its
    # teacher's `wt100`, which is the point of that fix: the two sides agree" -- was WRONG. `wt`
    # is LAM_TAS, the coherent tas/tdps penalty; `warm` is LAM_WARM, the warm-ocean bound. They are
    # two different constraints. What agrees across the two stages in THIS set is LAM_TAS only: its
    # teacher has no warm-ocean penalty and puts 8.77% of synthetic rows drawn above the cache's own
    # per-SIC tos ceiling into ice GROWTH, against this student's 0.07%. See "s64wtghw" below,
    # which is this set with that half actually delivered. No shipped result was polluted: the
    # penalty's support lies strictly off the data distribution and the mask set never covers tos,
    # so the teacher's violation had no path through distillation.
    # The gate was swept for THIS set and NOT inherited: north (0.14, 0.055, 0.93, 0.03) at TRAIN
    # CORR 0.97681, south (0.16, 0.115) at 0.95025. The southern pair moves a long way from s64wt's
    # (0.01, 0.005) because this low band carries its own gate unit.
    "s64wtgh": ("_hw2curvtanh100zeroprop_lap_gatehead",
                "_hw2curvtanh100selfdist1_dist64_l1_wt100_mtas100_md_warm100_s64_lap",
                "_hw2curvtanh100statemonog0.3_notos_lap",
                dict(gate_low_center=0.14, gate_width=0.055,
                     gate_high_center=0.93, gate_width_high=0.03)),
    # [2026-12-04] "s64wtghw": s64wtgh with the warm-ocean bound finally on the mid TEACHER as well
    # as the student. The 128-wide teacher was retrained with LAM_WARM (notebook §5) and the 64-wide
    # student re-distilled from THAT teacher; the low and high bands are s64wtgh's own checkpoints,
    # byte for byte, so only the mid band and therefore the gate can move.
    #   teacher val 0.056665 -> 0.055755 (BETTER), student val 0.057438 -> 0.057478 (a wash)
    #   warm bound on synthetic rows above the cache's per-SIC tos ceiling, mean relu(tendency)^2:
    #     teacher 2.02e-05 -> 6.39e-08 (8.77% -> 0.11% of rows growing ice); student 2.44e-07 ->
    #     2.21e-07 (0.07% -> 0.07%). The student barely moves BY CONSTRUCTION -- the constraint's
    #     support is off the data distribution -- so this closes the chain rather than improving fit.
    # Gate SWEPT for THIS set, TRAIN years only, no incumbent: north (0.13, 0.06, 0.93, 0.025) at
    # TRAIN CORR 0.97662 / VAL 0.97251, south (0.18, 0.095) at 0.95152 / 0.95405. The north is a
    # wash against s64wtgh's 0.97681 inside a flat ridge the sweep measures (widths 0.055 and 0.060
    # tie at 0.97662 here and tied at 0.97664 in s64wtgh's sweep) and the high centre does not move.
    # Offline TEST all-years CORR 0.96160 north / 0.95328 south, against s64wtgh's 0.96155 /
    # 0.95326: indistinguishable, ~30x below this project's 0.0015 segment noise.
    "s64wtghw": ("_hw2curvtanh100zeroprop_lap_gatehead",
                 "_hw2curvtanh100selfdist1_dist64_l1_wt100_warm100_mtas100_md_warm100_s64_lap",
                 "_hw2curvtanh100statemonog0.3_notos_lap",
                 dict(gate_low_center=0.13, gate_width=0.06,
                      gate_high_center=0.93, gate_width_high=0.025)),
    # [2026-12-08] "s64wtghw_1degc1": s64wtghw_1deg with the CURVATURE-STENCIL DEFECT REMOVED.
    # The same four recorded band invocations, with CACHE_TAG=_1degc1lap in place of _1deglap and
    # nothing else changed (train_1degc1lap_{low,mid_teacher,mid_student,high}.log).
    #
    # What the new cache fixes, and it is a defect rather than a variant: build_cache_v2 applied
    # cross_offset_cells to the neighbour SAMPLING, so the one-degree caches got a +-2 cell
    # CURVATURE column as well as a +-2 cell gradient. The gradient wants that -- a fixed angular
    # baseline, because advection has a physical speed. The curvature column is the opposite, and
    # that file says so ("a 2-cell checkerboard has per-cell curvature +-1 at ANY resolution. Being
    # grid-relative, its magnitude carries no physical meaning across grids"). A +-2 second
    # difference is identically 0 on a one-cell alternation, so `_1deglap`'s curvature column reads
    # exactly 0.000000 on the one mode it exists to damp, while the centred gradient columns read 0
    # there too on every grid by construction. No channel at all. curvature_offset_cells=1 restores
    # it: measured on cross_lap_oc2_c1, -0.197375 on that alternation (pre-tanh -0.100000), the same
    # value the shipped +-1 configuration reads at either resolution, with the gradient columns
    # bit-identical to cross_lap_oc2 at every wavelength.
    #
    # TWO DEFECTS ARE FIXED HERE, NOT ONE, and neither is an option. Besides the curvature stencil,
    # cache_curv_1deglap predates build_cache_v2's `stable_std`, so it stores a float32 reduction of
    # the six base columns' mean and std -- tos's std is 685x off (rebuild_1deg_caches_stable_std.py
    # measured it). Today's builder accumulates in float64. NO ABLATION AND NO CONTROL ARM IS OWED
    # for either (client, 2026-12-08): a debug fix is not a variant, so there is no increment to
    # attribute and nothing to hold fixed. The comparison this row exists for is the shipped two-
    # degree arm against a CORRECT one-degree arm, not this row against s64wtghw_1deg.
    # (A control cache with the defective stencil and today's statistics was built before that was
    # settled, and was DELETED on 2026-12-08 along with its builder, by the same principle: keeping
    # it invites someone to train the comparison that is not owed.)
    #
    # REPRODUCING THE CACHE from this release. build_cache_v2 here carries the fix, so the pair is
    # the release notebook's own two calls with spatial_block 2 -> 1 and the two offsets stated:
    #   low+mid  build_cache(..., spatial_block=1, cross_offset_cells=2, curvature_offset_cells=1,
    #                        out_path="cache_curv_1degc1lap/...")
    #   high     the same two offsets, out_path="cache_high_wide_curv_1degc1lap/..."
    # Passing cross_offset_cells=2 without curvature_offset_cells now RAISES rather than silently
    # rebuilding the defect, which is the point of the parameter.
    # GATE: all-None on purpose, so gate_sweep_banded_v4.py treats this as NO_INCUMBENT. It must be
    # swept on the TRAIN years, on the one-degree grid with cross_lap_oc2_c1, in BOTH hemispheres.
    # Every band changed, so neither hemisphere's gate may be inherited from anything.
    # HIGH BAND NAME. The three suffixes below are the names the four recorded invocations
    # ACTUALLY wrote, verified against checkpoints_hemisphere_unified_rld_tdps on 2026-12-08. The
    # high one carries NO `_s64` token, where s64wtghw_1deg's does, and the FIT IS THE SAME
    # REGIME -- run_high_statemono.py adds no token for stable_stats (it says so, at
    # VAL_STATS_AFTER), so the `_s64_1deglap` band got its token by hand on 2026-11-29 when
    # float32 statistics were still the default. Today rollout_lib's STABLE_STATS defaults True
    # and the log records it (`stable_stats=True`, train_1degc1lap_high.log line 1), so the fit is
    # the float64-statistics one s64wtghw_1deg's row requires -- and on this cache it is also what
    # the stored statistics are, the second defect fixed above. The name is left as the recorded
    # invocation wrote it rather than renamed to match the older arm, so the row and the log agree.
    "s64wtghw_1degc1": ("_hw2curvtanh100zeroprop_1degc1lap_gatehead",
                        "_hw2curvtanh100selfdist1_dist64_l1_wt100_warm100_mtas100_md_warm100_s64_1degc1lap",
                        "_hw2curvtanh100statemonog0.3_notos_1degc1lap",
    # GATE SWEPT FOR THIS SET 2026-12-08 on the TRAIN years, on the one-degree grid with
    # cross_lap_oc2_c1, BOTH hemispheres, NO_INCUMBENT (the row was created with all four values
    # None so nothing could be inherited). Logs gate_sweep_s64wtghw_1degc1_{north,south}.log.
    #   north (0.04, 0.05, 0.93, 0.05)  TRAIN CORR 0.97470 / RMSE 0.08567 / yearly-min -0.0036
    #                                   single VAL check 0.97342
    #   south (0.02, 0.03)              TRAIN CORR 0.95372 / RMSE 0.12951 / yearly-min -0.0230
    #                                   single VAL check 0.95583
    # Against s64wtghw_1deg (north 0.97564 TRAIN / 0.97449 VAL, south 0.95516 / 0.95660) these are
    # lower by 0.00094 north and 0.00144 south on TRAIN. That is inside the flatness this sweep
    # measures on its own low axes (see the interior check below, where two neighbours tie with the
    # optimum to five places) and inside the spread across years, so it is not read as a cost of
    # fixing the cache and is not carried into the paper as one. Nor would it be a reason to keep
    # the defective cache: a +-2 cell curvature column is identically zero on the grid-scale mode
    # it exists to damp and a tos std 685x off is wrong input scaling. Neither is a tuning choice.
    # The high centre came out 0.93 and the high width 0.05 for the FOURTH independent sweep in
    # this lineage; only the two low axes moved. Read that move as nothing -- this sweep's own
    # interior check reports low width 0.045 and 0.055 as HIGHER than the optimum (tied at 0.97470
    # to five places), i.e. the low axes are the same flat ridge every sweep here finds. The low
    # weight at SIC=0 is 0.690, against 0.841 for s64wtghw_1deg: closer to the 0.65 separation
    # floor, still inside it. SOUTH is the same (0.02, 0.03) both other one-degree arms swept to,
    # independently re-derived because every band moved here; it sits ON the separation boundary
    # (low@SIC=0 is 0.661 against the required 0.65), as the southern gate does in every set.
                        dict(gate_low_center=0.04, gate_width=0.05,
                             gate_high_center=0.93, gate_width_high=0.05)),
    # The ONE-DEGREE counterpart of the shipped set, for the paper's cross-resolution comparison.
    # NOT shipped and NOT a release candidate: this release carries neither its weights nor the two
    # one-degree caches they are normalised by, and the cache those weights were fitted on carries
    # a BUILDER DEFECT (see cross_lap_oc2 below). The row is here so the comparison is reproducible
    # from the released code, and because the suffixes are what fix the cache routing and the cross
    # builder.
    # Only the MID band was retrained: s64wtghw differs from s64wtgh in exactly one thing (the
    # warm-ocean penalty on the 128-wide mid TEACHER), so the one-degree teacher was retrained with
    # it and the 64-wide student re-distilled from THAT teacher, on cache_curv_1deglap. The LOW
    # band is s64wtgh_1deg's own -- its recipe never carried that penalty. The HIGH band is the
    # `_s64` fit (float64 input statistics) and that is not a free choice: on the one-degree cache
    # the float32-fitted band's val objective is minimised at EPOCH 1, so val selection there
    # yields an untrained network, while the `_s64` band is val-selected at a real epoch. At two
    # degrees the same swap was measured free (val 0.01005 -> 0.01006). It is the smallest
    # available mismatch against the shipped two-degree arm, and it is a mismatch.
    # Gate SWEPT for this set on the TRAIN years, on the one-degree grid with cross_lap_oc2, in
    # BOTH hemispheres, with no incumbent -- the mid band moved and the mid band is in the southern
    # blend, so neither gate could be inherited.
    #   north (0.05, 0.03, 0.93, 0.05)  TRAIN CORR 0.97564, single VAL check 0.97449
    #   south (0.02, 0.03)              TRAIN CORR 0.95516, single VAL check 0.95660
    "s64wtghw_1deg": ("_hw2curvtanh100zeroprop_1deglap_gatehead",
                      "_hw2curvtanh100selfdist1_dist64_l1_wt100_warm100_mtas100_md_warm100_s64_1deglap",
                      "_hw2curvtanh100statemonog0.3_notos_s64_1deglap",
                      dict(gate_low_center=0.05, gate_width=0.03,
                           gate_high_center=0.93, gate_width_high=0.05)),
    "s64wt": ("_hw2curvtanh100zeroprop_lap",
              "_hw2curvtanh100selfdist1_dist64_l1_wt100_mtas100_md_s64_lap",
              "_hw2curvtanh100statemonog0.3_notos_lap",
              dict(gate_low_center=0.19, gate_width=0.05,
                   gate_high_center=0.94, gate_width_high=0.035)),
    # the set s64wt replaced, two sets back now. Its mid band is the distilled student retrained with the input statistics
    # accumulated in float64: a float32 reduction cancels on the near-constant under-ice ocean
    # temperature column, which left that column's standard deviation 1.2744x too large and its mean
    # 0.339 K high, displacing the column by 0.79 sigma. The high band DROPS the ocean temperature
    # rather than carrying either of its forms, so its in_dim is one NARROWER than the sets above and
    # it needs no tos_column.txt. The gate is this set's own, re-swept on the TRAIN years alone, and
    # its optimum was interior in every parameter.
    "s64notos": ("_hw2curvtanh100zeroprop_lap",
                 "_hw2curvtanh100selfdist1_dist64_l1_mtas100_md_s64_lap",
                 "_hw2curvtanh100statemonog0.3_notos_lap",
                 dict(gate_low_center=0.19, gate_width=0.05,
                      gate_high_center=0.94, gate_width_high=0.035)),
    # the package s64notos replaced: the mid band distilled, under the coherent-warming penalty, from
    # a teacher that carries the same penalty, and the high band on the INDICATOR form of the
    # ocean-temperature column. Kept so a result recorded against it can be reproduced.
    "wttos": ("_hw2curvtanh100zeroprop_lap",
              "_hw2curvtanh100selfdist1_dist64_l1_wt100_mtas100_md_lap",
              "_hw2curvtanh100statemonog0.3_tosindicator3_lap",
              dict(gate_low_center=0.21, gate_width=0.02,
                   gate_high_center=0.65, gate_width_high=0.05)),
    # the package wttos replaced, kept for the same reason
    "hw2curvtanh100lapmtas": ("_hw2curvtanh100zeroprop_lap",
                              "_hw2curvtanh100selfdist1_dist64_l1_mtas100_md_lap",
                              "_hw2curvtanh100statemonog0.3_lap",
                              dict(gate_low_center=0.20, gate_width=0.035,
                                   gate_high_center=0.65, gate_width_high=0.05)),
    "hw2curvtanh100dist48": ("_hw2curvtanh100zeroprop", "_hw2curvtanh100selfdist1_dist48_l1",
                             "_hw2curvtanh100statemonog0.3",
                             dict(gate_low_center=0.20, gate_width=0.035,
                                  gate_high_center=0.65, gate_width_high=0.05)),
    "hw2curvtanh100h128": ("_hw2curvtanh100zeroprop", "_hw2curvtanh100selfdist1_h128",
                           "_hw2curvtanh100statemonog0.3",
                           dict(gate_low_center=0.20, gate_width=0.035,
                                gate_high_center=0.65, gate_width_high=0.05)),
    "hw2curvtanh100h192": ("_hw2curvtanh100zeroprop", "_hw2curvtanh100selfdist1_h192",
                           "_hw2curvtanh100statemonog0.3",
                           dict(gate_low_center=0.20, gate_width=0.035,
                                gate_high_center=0.65, gate_width_high=0.05)),
    "hw2curvtanh100ls0.1": ("_hw2curvtanh100zeroprop", "_hw2curvtanh100selfdist1_ls0.1",
                            "_hw2curvtanh100statemonog0.3",
                            dict(gate_low_center=0.20, gate_width=0.035,
                                 gate_high_center=0.65, gate_width_high=0.05)),
    "hw2curvtanh100ls0.2": ("_hw2curvtanh100zeroprop", "_hw2curvtanh100selfdist1_ls0.2",
                            "_hw2curvtanh100statemonog0.3",
                            dict(gate_low_center=0.20, gate_width=0.035,
                                 gate_high_center=0.65, gate_width_high=0.05)),
    "hw2curvtanh100mono100": ("_hw2curvtanh100zeroprop", "_hw2curvtanh100selfdist1_m100",
                              "_hw2curvtanh100statemonog0.3",
                              dict(gate_low_center=0.20, gate_width=0.035,
                                   gate_high_center=0.65, gate_width_high=0.05)),
    "hw2curvtanh100mono10": ("_hw2curvtanh100zeroprop", "_hw2curvtanh100selfdist1_m10",
                             "_hw2curvtanh100statemonog0.3",
                             dict(gate_low_center=0.20, gate_width=0.035,
                                  gate_high_center=0.65, gate_width_high=0.05)),
    "hw2curvtanh100southhigh": ("_hw2curvtanh100zeroprop", "_hw2curvtanh100selfdist1",
                                "_hw2curvtanh100southtaper",
                                dict(gate_low_center=0.20, gate_width=0.035,
                                     gate_high_center=0.65, gate_width_high=0.05)),
    "hw2curvtanh100pooledhigh": ("_hw2curvtanh100zeroprop", "_hw2curvtanh100selfdist1",
                                 "_hw2curvtanh100pooled",
                                 dict(gate_low_center=0.20, gate_width=0.035,
                                      gate_high_center=0.65, gate_width_high=0.05)),
    # No sharpened set is listed on purpose. Inference-time branch sharpening was evaluated through
    # the full chain on 2026-10-13 and CLOSED: the hedged combination is the squared-loss optimum, so
    # sharpening degrades accuracy by construction, the training-time form scores BELOW the baseline
    # at every temperature, and the deployed function would differ from the fitted one with nothing in
    # the objective sanctioning it. The high_temp plumbing below is kept for diagnostics only.
    "hw2curvtanh100statemono": ("_hw2curvtanh100", "_hw2curvtanh100statemonog1",
                                "_hw2curvtanh100statemonog0.3",
                                dict(gate_low_center=0.20, gate_width=0.035,
                                     gate_high_center=0.65, gate_width_high=0.05)),
    "hw2curvtanh_m0.3": ("_hw2curvtanh100", "_hw2curvtanh100m0.3", "_hw2curvtanh100",
                         dict(gate_low_center=0.20, gate_width=0.05,
                              gate_high_center=0.65, gate_width_high=0.05)),
    "hw2curvtanh_m1": ("_hw2curvtanh100", "_hw2curvtanh100m1", "_hw2curvtanh100",
                       dict(gate_low_center=0.20, gate_width=0.035,
                            gate_high_center=0.65, gate_width_high=0.05)),
    "monotas100": ("_hw2curvtanh100mt100", None, "_hw2curvtanh100mt100",
                   {"gate_low_center": 0.2, "gate_width": 0.035, "gate_high_center": 0.65, "gate_width_high": 0.05}),
    "monotas300": ("_hw2curvtanh100mt300", None, "_hw2curvtanh100mt300",
                   {"gate_low_center": 0.2, "gate_width": 0.035, "gate_high_center": 0.65, "gate_width_high": 0.05}),
    # [2026-10-08] MID band retrained on SIC [0.10, 1.00] instead of [0.10, 0.90], so it carries the
    # dense pack's data (820,921 northern samples against 198,987) while still being gated out above
    # 0.65. Low and high are the untouched hw2curvtanh100 checkpoints. Its own swept gate moved only
    # the low/mid boundary, 0.20/0.035 -> 0.14/0.06; the high gate did not move, as expected since
    # the high band did not change. Single-step CORR is strictly non-losing (+0.033 at SIC 0.30-0.50,
    # 0.000 above 0.75) but the free rollout is 0.0026 (north) and 0.0074 (south) WORSE, both inside
    # the ~0.01 seed-to-seed band, so this is unresolved rather than adopted.
    "hw2curvtanh_midwide": ("_hw2curvtanh100", "_hw2curvtanh100midwide", "_hw2curvtanh100",
                            dict(gate_low_center=0.14, gate_width=0.06,
                                 gate_high_center=0.65, gate_width_high=0.05)),
    "hw2curvtanh100": ("_hw2curvtanh100", None, "_hw2curvtanh100",
                       dict(gate_low_center=0.20, gate_width=0.035,
                            gate_high_center=0.65, gate_width_high=0.05)),
    "hw2curvdamp100": ("_hw2curvdamp100", None, "_hw2curvdamp100",
                       dict(gate_low_center=0.20, gate_width=0.035,
                            gate_high_center=0.65, gate_width_high=0.05)),
    # the 3-column curvature weights WITH the one-sided damping penalty; their own (nosmooth) gate
    "curvdamp100":   ("_curv_curvdamp100",   None, "_curv_curvdamp100",   GATE_NOSMOOTH),
    "curvdamp1000":  ("_curv_curvdamp1000",  None, "_curv_curvdamp1000",  GATE_NOSMOOTH),
    "mid_b0":   ("_highwide2", "_highwide2_mg0.01b0",   "_highwide2", GATE_HIGHWIDE),
    "mid_b0.1": ("_highwide2", "_highwide2_mg0.01b0.1", "_highwide2", GATE_HIGHWIDE),
    "mid_b0.3": ("_highwide2", "_highwide2_mg0.01b0.3", "_highwide2", GATE_HIGHWIDE),
    "shipped":   ("_nosmooth",  "_nosmooth",         GATE_NOSMOOTH),
    "highwide2": ("_highwide2", "_highwide2",        GATE_HIGHWIDE),
    "gr0.001":   ("_highwide2", "_highwide2_gr0.001b0.1", GATE_HIGHWIDE),
    "gr0.003":   ("_highwide2", "_highwide2_gr0.003b0.1", GATE_HIGHWIDE),
    "gr0.01":    ("_highwide2", "_highwide2_gr0.01b0.1",  GATE_HIGHWIDE),
    "vb0.03":    ("_highwide2", "_highwide2_vb0.03", GATE_HIGHWIDE),
    "vb0.1":     ("_highwide2", "_highwide2_vb0.1",  GATE_HIGHWIDE),
    "vb0.3":     ("_highwide2", "_highwide2_vb0.3",  GATE_HIGHWIDE),
    "vb1":       ("_highwide2", "_highwide2_vb1",    GATE_HIGHWIDE),
    "vb3":       ("_highwide2", "_highwide2_vb3",    GATE_HIGHWIDE),
}

# [2026-10-01] EXPLICIT suffix -> cache maps. Substring tests were wrong three separate times
# today: "highwide2" contains "highwide", "hw2curvtanh100" contains "curv" but is not the raw-curv
# set, and a mis-resolved high-band cache mis-normalises every input (it collapsed a free rollout to
# CORR 0.717 and inflated a measured gain to 1.58). A missing key now raises instead of guessing.
_LOWMID = {"_nosmooth": "cache_rld_ablation_nosmooth",
           "_highwide": "cache_rld_ablation_nosmooth",
           "_highwide2": "cache_rld_ablation_nosmooth",
           "_curv": "cache_rld_ablation_curv",
           "_curv_curvdamp100": "cache_rld_ablation_curv",
           "_curv_curvdamp1000": "cache_rld_ablation_curv",
           "_curv_curvdamp10000": "cache_rld_ablation_curv",
           "_hw2curvdamp100": "cache_rld_ablation_curv",
           "_hw2curvtanh100": "cache_curv_tanh",
           "_hw2curvtanh100mt100": "cache_curv_tanh", "_hw2curvtanh100mt300": "cache_curv_tanh",
           "_hw2curvtanh100mt2100": "cache_curv_tanh", "_hw2curvtanh100mt2300": "cache_curv_tanh",
           "_hw2curvtanh100m0.3": "cache_curv_tanh",
           "_hw2curvtanh100m1": "cache_curv_tanh",
           # [2026-10-13] the SIC loss-weight ablation arms (high band only; the low/mid pieces are
           # the adopted ones, so these map to the same low/mid cache as the adopted set)
           "_hw2curvtanh100sicwtaper": "cache_curv_tanh",
           "_hw2curvtanh100sicwflat": "cache_curv_tanh",
           # [2026-10-13] LOW band retrained on caches that keep the SIC == 0 mass point. These MUST
           # map to their own cache: the band's normalisation statistics come from it, and including
           # ~20% or ~86% zeros shifts the siconc mean and std.
           "_hw2curvtanh100zeroprop": "cache_curv_tanh_zeroprop",
           "_hw2curvtanh100zeroall": "cache_curv_tanh_zeroall",
           "_hw2curvtanh100pooled": "cache_curv_tanh",
           # [2026-10-14] mid band retrained with a lower radiation monotonicity weight
           # [2026-10-14] mid band retrained with label smoothing on the direction classifier
           # [2026-10-15] mid band at greater width. The transition zone's gap against a free tree is
           # mostly the DIRECTION decision and raising the classification weight makes it worse, so
           # the deficit is representational rather than a matter of loss balance.
           # [2026-10-15] narrow students distilled from the 128-wide teacher: the transition-zone
           # gain at the shipped parameter count, or below it.
           "_hw2curvtanh100selfdist1_dist64_l1": "cache_curv_tanh",
           "_hw2curvtanh100selfdist1_dist48_l1": "cache_curv_tanh",
           "_hw2curvtanh100selfdist1_h128": "cache_curv_tanh",
           "_hw2curvtanh100selfdist1_h192": "cache_curv_tanh",
           "_hw2curvtanh100selfdist1_ls0.1": "cache_curv_tanh",
           "_hw2curvtanh100selfdist1_ls0.2": "cache_curv_tanh",
           "_hw2curvtanh100selfdist1_m100": "cache_curv_tanh",
           "_hw2curvtanh100selfdist1_m10": "cache_curv_tanh",
           "_hw2curvtanh100southtaper": "cache_curv_tanh",
           "_hw2curvtanh100southflat": "cache_curv_tanh",
           # [2026-10-11] mid band retrained with the global state-contraction penalty (lambda 1);
           # same cache as the control mid band, only the weights differ
           "_hw2curvtanh100statemonog1": "cache_curv_tanh",
           # [2026-10-12] mid band with thermodynamic input masking on top of statemono lambda 1
           "_hw2curvtanh100robust0.5": "cache_curv_tanh",
           "_hw2curvtanh100robust0.15": "cache_curv_tanh",
           "_hw2curvtanh100selfdist1": "cache_curv_tanh",
           "_hw2curvtanh100selfdist3": "cache_curv_tanh",
           "_hw2curvtanh100robust0.3": "cache_curv_tanh",
           # load() evaluates LOWMID_CACHE_FOR for every band including "high", so the high band's
           # own suffix needs an entry here too even though only HIGH_CACHE_FOR is used for it
           "_hw2curvtanh100statemonog0.3": "cache_curv_tanh",
           "_hw2curvtanh100histbb0.3": "cache_curv_tanh",
           # [2026-10-08] mid band retrained on SIC [0.10, 1.00]; the low band files in this dir are
           # symlinks to cache_curv_tanh and the mid band files to cache_midhigh, so each band keeps
           # the normalisation of the data it was trained on
           "_hw2curvtanh100midwide": "cache_curv_tanh_midwide"}
_HIGH = {"_nosmooth": "cache_rld_ablation_nosmooth",
         "_highwide": "cache_high_wide",
         "_highwide2": "cache_high_wide",
         "_curv": "cache_rld_ablation_curv",
         "_curv_curvdamp100": "cache_rld_ablation_curv",
         "_curv_curvdamp1000": "cache_rld_ablation_curv",
         "_curv_curvdamp10000": "cache_rld_ablation_curv",
         "_hw2curvdamp100": "cache_high_wide_curv",
         "_hw2curvtanh100": "cache_high_wide_curv_tanh",
           "_hw2curvtanh100mt100": "cache_high_wide_curv_tanh",
           "_hw2curvtanh100mt2100": "cache_high_wide_curv_tanh",
           "_hw2curvtanh100mt2300": "cache_high_wide_curv_tanh",
           "_hw2curvtanh100mt300": "cache_high_wide_curv_tanh",
         "_hw2curvtanh100m0.3": "cache_high_wide_curv_tanh",
         # [2026-10-11] high band with the global state-contraction penalty (lambda 0.3)
         "_hw2curvtanh100statemonog0.3": "cache_high_wide_curv_tanh",
         "_hw2curvtanh100histbb0.3": "cache_high_wide_curv_tanh",
         # [2026-10-14] the high band trained on BOTH hemispheres. Its normalisation must come from
         # the POOLED statistics, so POOLED_HIGH below routes it to make_pooled_loaders.
         "_hw2curvtanh100pooled": "cache_high_wide_curv_tanh",
         "_hw2curvtanh100southtaper": "cache_high_wide_curv_tanh",
         "_hw2curvtanh100southflat": "cache_high_wide_curv_tanh",
         # [2026-10-13] the SIC loss-weight ablation arms, both normalised to mean weight 1
         "_hw2curvtanh100sicwtaper": "cache_high_wide_curv_tanh",
         "_hw2curvtanh100sicwflat": "cache_high_wide_curv_tanh",
         "_hw2curvtanh100m1": "cache_high_wide_curv_tanh"}


# [2026-10-15] the physical-Laplacian variant rebuilds ALL THREE bands into one pair of caches
# (cache_curv_lap for low+mid, cache_high_wide_curv_lap for high), so a trailing _lap routes there by
# rule instead of needing one literal entry per band suffix.
# The ARCHITECTURE and loss markers appended after the cache marker are stripped first: the cache a
# band was trained on is decided by the cache marker alone, and a band named *_lap_gatehead or
# *_warm100_s64_lap must route to the same cache as the rest of its package. Shared by both routers
# below so that the two can never disagree about which markers are part of the cache name.
def _CACHE_BASE(suffix):
    return (suffix.split("_mg")[0].split("_var")[0].split("_gr")[0].split("_vb")[0]
            .split("_gatehead")[0].split("_trainsel")[0].replace("_warm100", ""))


def LOWMID_CACHE_FOR(suffix):
    base = _CACHE_BASE(suffix)
    # _1deglap BEFORE _lap, and the order is load-bearing: "_1deglap".endswith("_lap") is True, so
    # the _lap rule below would send a one-degree band to the TWO-degree cache and normalise it
    # with statistics it was never fitted on. A name test that ends at the cache marker instead of
    # matching it is the defect family this release's own gate checks were extended for.
    # [2026-12-08] _1degc1lap BEFORE _1deglap, for the reason the _1deglap test comes
    # before _lap: "_1degc1lap".endswith("_1deglap") is FALSE, but a future test written
    # with `in` instead of `endswith` would match both, and the caches differ.
    if base.endswith("_1degc1lap"):
        return "cache_curv_1degc1lap"
    if base.endswith("_1deglap"):
        return "cache_curv_1deglap"
    if base.endswith("_lap"):
        return "cache_curv_lap"
    if base not in _LOWMID:
        raise KeyError(f"no low/mid cache registered for suffix {suffix!r} (base {base!r})")
    return _LOWMID[base]


def HIGH_CACHE_FOR(suffix):
    base = _CACHE_BASE(suffix)
    # [2026-12-08] _1degc1lap BEFORE _1deglap, for the reason the _1deglap test comes
    # before _lap: "_1degc1lap".endswith("_1deglap") is FALSE, but a future test written
    # with `in` instead of `endswith` would match both, and the caches differ.
    if base.endswith("_1degc1lap"):
        return "cache_high_wide_curv_1degc1lap"
    if base.endswith("_1deglap"):           # see LOWMID_CACHE_FOR: this test must come first
        return "cache_high_wide_curv_1deglap"
    if base.endswith("_lap"):
        return "cache_high_wide_curv_lap"
    if base not in _HIGH:
        raise KeyError(f"no high cache registered for suffix {suffix!r} (base {base!r})")
    return _HIGH[base]


BANDS = {"low":  (L.ChangeGateClassifier,    True,  "sic+sst+rsds+rld+sfcwind+tas+tdps", "unified_low_gradbasis_cross_sep_radrobust"),
         "mid":  (L.RelaxationMoEClassifier, True,  "sic+sst+rsds+rld+sfcwind+tas+tdps", "unified_mid_gradbasis_cross_sep_radrobust"),
         "high": (L.RelaxationMoEClassifier, False, "sic+sst+rsds+rld+sfcwind+tas",      "north_high_gradbasis_cross_sep_radrobust")}

_orig = R.build_blocked_fields_2deg
torch.set_grad_enabled(False)


def cross_truegrad(sic2d, lat_coarse=None):
    lp = np.empty_like(sic2d); lp[1:] = sic2d[:-1]; lp[0] = np.nan
    ln = np.empty_like(sic2d); ln[:-1] = sic2d[1:]; ln[-1] = np.nan
    d0 = lambda nb: np.where(np.isfinite(nb), nb - sic2d, 0.0).astype(np.float32)
    return 2.0 * np.stack([(d0(lp) - d0(ln)) / 2.0,
                           (d0(np.roll(sic2d, 1, 1)) - d0(np.roll(sic2d, -1, 1))) / 2.0], axis=-1)


def cross_tanh(sic2d, lat_coarse=None):
    """The SHIPPED three-column form on a ONE-DEGREE grid: the 2.0 rescales a one-degree neighbour
    difference to the two-degree arc the caches were built on. The curvature column is grid-relative
    and therefore NOT rescaled, only bounded by tanh(c / 0.5)."""
    lp = np.empty_like(sic2d); lp[1:] = sic2d[:-1]; lp[0] = np.nan
    ln = np.empty_like(sic2d); ln[:-1] = sic2d[1:]; ln[-1] = np.nan
    d0 = lambda nb: np.where(np.isfinite(nb), nb - sic2d, 0.0).astype(np.float32)
    n_d, s_d = d0(lp), d0(ln)
    w_d, e_d = d0(np.roll(sic2d, 1, 1)), d0(np.roll(sic2d, -1, 1))
    return np.stack([2.0 * (n_d - s_d) / 2.0, 2.0 * (w_d - e_d) / 2.0,
                     np.tanh(((w_d + e_d) / 2.0) / 0.5).astype(np.float32)], axis=-1)


def cross_lap(sic2d, lat_coarse=None):
    """[2026-10-15] Same, with the curvature column replaced by the PHYSICAL Laplacian on the lat-lon
    grid: ((W-C)+(E-C))/2 + cos^2(lat) ((N-C)+(S-C))/2. Dividing the true Laplacian through by its
    1/cos^2 zonal coefficient keeps the zonal term at 1, which is what the tanh scale of 0.5 and the
    column's whole trained range are calibrated to, so only the meridional term is new.

    Requires lat_coarse on every call: set R.CROSS_NEEDS_LAT = True wherever this is installed."""
    assert lat_coarse is not None, "cross_lap needs lat_coarse; set R.CROSS_NEEDS_LAT = True"
    lp = np.empty_like(sic2d); lp[1:] = sic2d[:-1]; lp[0] = np.nan
    ln = np.empty_like(sic2d); ln[:-1] = sic2d[1:]; ln[-1] = np.nan
    d0 = lambda nb: np.where(np.isfinite(nb), nb - sic2d, 0.0).astype(np.float32)
    n_d, s_d = d0(lp), d0(ln)
    w_d, e_d = d0(np.roll(sic2d, 1, 1)), d0(np.roll(sic2d, -1, 1))
    cl2 = (np.maximum(np.cos(np.deg2rad(np.asarray(lat_coarse, dtype=np.float64))), 1e-3) ** 2
           ).astype(np.float32)[:, None]
    curv = (w_d + e_d) / 2.0 + cl2 * (n_d + s_d) / 2.0
    return np.stack([2.0 * (n_d - s_d) / 2.0, 2.0 * (w_d - e_d) / 2.0,
                     np.tanh(curv / 0.5).astype(np.float32)], axis=-1)


def cross_lap_2deg(sic2d, lat_coarse=None):
    """The three shipped columns on the TWO-DEGREE grid, i.e. the form the 2 deg CACHES hold and the
    form a 2 deg-trained band sees on its OWN grid.

    This is cross_lap with the factor of two removed. cross_lap exists to serve 2 deg-trained
    weights at ONE degree: there a single cell is 1 deg, so the centred difference has to be
    multiplied by 2 to land back in the per-2-deg units the weights were trained in. On the 2 deg
    grid one cell ALREADY is the reference arc and no factor belongs.

    It is also the right form for serving the ONE-degree-trained bands at 2 deg: their stencil is
    +-2 cells of 1 deg = a 2 deg arc with no rescaling, and +-1 cell of 2 deg is the same arc, also
    with no rescaling. The arc and the scaling match, which is why a cross-resolution score in that
    direction is meaningful at all."""
    assert lat_coarse is not None, "cross_lap_2deg needs lat_coarse; set R.CROSS_NEEDS_LAT = True"
    lp = np.empty_like(sic2d); lp[1:] = sic2d[:-1]; lp[0] = np.nan
    ln = np.empty_like(sic2d); ln[:-1] = sic2d[1:]; ln[-1] = np.nan
    d0 = lambda nb: np.where(np.isfinite(nb), nb - sic2d, 0.0).astype(np.float32)
    n_d, s_d = d0(lp), d0(ln)
    w_d, e_d = d0(np.roll(sic2d, 1, 1)), d0(np.roll(sic2d, -1, 1))
    cl2 = (np.maximum(np.cos(np.deg2rad(np.asarray(lat_coarse, dtype=np.float64))), 1e-3) ** 2
           ).astype(np.float32)[:, None]
    curv = (w_d + e_d) / 2.0 + cl2 * (n_d + s_d) / 2.0
    return np.stack([(n_d - s_d) / 2.0, (w_d - e_d) / 2.0,
                     np.tanh(curv / 0.5).astype(np.float32)], axis=-1)


def cross_lap_oc2(sic2d, lat_coarse=None):
    """The three columns as the ONE-DEGREE cache builds them, for weights FITTED on that cache
    (`_1deglap`). Not shipped: the released package is the two-degree-trained set, and this builder
    exists so the cross-resolution comparison in the paper is reproducible from this file.

    cross_lap serves TWO-degree-trained weights on a one-degree grid: it differences the immediate
    neighbours and multiplies the two gradient columns by 2.0 to put a one-degree difference back
    into the per-two-degree units those weights were trained in. The one-degree CACHE does
    something else -- build_cache_v2 with spatial_block=1, cross_offset_cells=2 samples the
    neighbours TWO cells away, which is already a two-degree arc, and applies no factor. Serving a
    `_1deglap` band with cross_lap would hand it a narrower stencil scaled by two: a different
    operator, off its training distribution.

    KNOWN DEFECT IN THE CACHE, and the reason this is a separate builder rather than a branch
    inside cross_lap: a +-2 stencil reads exactly 0.000000 on the one-degree two-cell alternation,
    where a +-1 stencil returns twice the alternation's amplitude at any resolution. The builder is
    faithful to the cache; the defect is in the cache builder. [2026-12-08] build_cache_v2 applies
    cross_offset_cells to the neighbour SAMPLING, so it reaches the curvature column as well as the
    two gradient columns -- and the two want opposite conventions. The gradient columns want the
    fixed angular baseline, because advection has a physical speed. The curvature column is
    GRID-RELATIVE and that file says so in its own words: "a 2-cell checkerboard has per-cell
    curvature +-1 at ANY resolution. Being grid-relative, its magnitude carries no physical meaning
    across grids." A column defined per cell wants +-1 cell on every grid. The fix is a separate
    curvature_offset_cells parameter, which this release's build_cache_v2 does not yet carry.

    NOTHING HERE IS ABOUT NYQUIST, and an earlier version of this docstring said it was. Neither
    grid undersamples its own two-cell mode; the one-degree grid represents that mode exactly. What
    the defect produces is a zero in one input column's response at a wavelength the grid resolves
    perfectly well. The same docstring also quoted 0.9640 as the two-degree arm's response on its
    own checkerboard: that number is tanh(2), the curvature column's own bound saturating at
    alternation amplitude 0.5, not an operator response."""
    assert lat_coarse is not None, "cross_lap_oc2 needs lat_coarse; set R.CROSS_NEEDS_LAT = True"
    oc = 2
    lp = np.empty_like(sic2d); lp[oc:] = sic2d[:-oc]; lp[:oc] = sic2d[:oc]
    ln = np.empty_like(sic2d); ln[:-oc] = sic2d[oc:]; ln[-oc:] = sic2d[-oc:]
    d0 = lambda nb: np.where(np.isfinite(nb), nb - sic2d, 0.0).astype(np.float32)
    n_d, s_d = d0(lp), d0(ln)
    w_d, e_d = d0(np.roll(sic2d, oc, 1)), d0(np.roll(sic2d, -oc, 1))
    # cast to float32 BEFORE squaring, which is the order build_cache_v2 uses; cross_lap squares in
    # float64 and casts after, the two differ by 6e-08 on a real field, and matching the CACHE is
    # the whole point of this builder
    cl2 = np.maximum(np.cos(np.deg2rad(np.asarray(lat_coarse))), 1e-3).astype(np.float32)[:, None] ** 2
    curv = (w_d + e_d) / 2.0 + cl2 * (n_d + s_d) / 2.0
    return np.stack([(n_d - s_d) / 2.0, (w_d - e_d) / 2.0,
                     np.tanh(curv / 0.5).astype(np.float32)], axis=-1)


def cross_lap_oc2_c1(sic2d, lat_coarse=None):
    """[2026-12-08] The three columns as the FIXED one-degree cache builds them (`_1degc1lap`):
    gradient on a +-2 cell stencil, curvature on a +-1 cell stencil.

    This is cross_lap_oc2 with the defect removed. The two kinds of column have opposite scale
    conventions and build_cache_v2 states both: the gradient takes a fixed ANGULAR baseline, so at
    one degree it samples two cells away and is not rescaled; the curvature column is deliberately
    GRID-RELATIVE ("a 2-cell checkerboard has per-cell curvature +-1 at ANY resolution"), so it
    samples the immediate neighbours on whatever grid it is given. cross_offset_cells used to reach
    both, which is how the `_1deglap` caches ended up with a +-2-cell curvature column that reads
    exactly 0.000000 on the one-degree two-cell alternation -- the one mode the column exists to
    damp, and one the centred gradient columns are blind to on every grid by construction.

    Mirrors build_cache_1deg_train_curv1.py's call exactly: cross_offset_cells=2,
    curvature_offset_cells=1. The float32 cast order on cos(lat) follows build_cache_v2's, as
    cross_lap_oc2's comment explains.

    Measured on this builder, 2026-12-08: on the one-degree two-cell alternation the curvature
    column returns twice the amplitude pre-tanh, exactly as the shipped +-1 configuration does at
    either resolution, against 0.000000 for cross_lap_oc2."""
    assert lat_coarse is not None, "cross_lap_oc2_c1 needs lat_coarse; set R.CROSS_NEEDS_LAT = True"
    d0 = lambda nb: np.where(np.isfinite(nb), nb - sic2d, 0.0).astype(np.float32)
    # gradient: +-2 cells = the fixed 2 deg arc at one degree, no rescaling
    oc = 2
    g_lp = np.empty_like(sic2d); g_lp[oc:] = sic2d[:-oc]; g_lp[:oc] = sic2d[:oc]
    g_ln = np.empty_like(sic2d); g_ln[:-oc] = sic2d[oc:]; g_ln[-oc:] = sic2d[-oc:]
    gn_d, gs_d = d0(g_lp), d0(g_ln)
    gw_d, ge_d = d0(np.roll(sic2d, oc, 1)), d0(np.roll(sic2d, -oc, 1))
    # curvature: +-1 cell, the grid-relative convention
    c_lp = np.empty_like(sic2d); c_lp[1:] = sic2d[:-1]; c_lp[:1] = sic2d[:1]
    c_ln = np.empty_like(sic2d); c_ln[:-1] = sic2d[1:]; c_ln[-1:] = sic2d[-1:]
    cn_d, cs_d = d0(c_lp), d0(c_ln)
    cw_d, ce_d = d0(np.roll(sic2d, 1, 1)), d0(np.roll(sic2d, -1, 1))
    cl2 = np.maximum(np.cos(np.deg2rad(np.asarray(lat_coarse))), 1e-3).astype(np.float32)[:, None] ** 2
    curv = (cw_d + ce_d) / 2.0 + cl2 * (cn_d + cs_d) / 2.0
    return np.stack([(gn_d - gs_d) / 2.0, (gw_d - ge_d) / 2.0,
                     np.tanh(curv / 0.5).astype(np.float32)], axis=-1)


def cross_for(*suffixes):
    """Pick the cross-column builder a set of checkpoints was TRAINED on. The curvature column is an
    input, so using the wrong one silently evaluates the model off its training distribution -- the
    same class of error as the 2026-10-13 smoothing bug. Deciding it from the suffixes rather than
    from a per-script flag means no caller can get it wrong by omission."""
    # The curvature column is decided by the CACHE the band was trained on, so an ARCHITECTURE
    # marker appended after it must be stripped before the test -- otherwise a band named
    # *_lap_gatehead reads as a different column from the rest of its own package and trips the
    # mixed-column assertion below. Stripping here keeps that assertion doing its real job.
    _col = _CACHE_BASE
    # The one-degree cache is its own column, and it is tested FIRST for the same reason the cache
    # routers test it first: "_1deglap".endswith("_lap") is True.
    onec1 = [bool(x) and _col(x).endswith("_1degc1lap") for x in suffixes if x is not None]
    if any(onec1):
        assert all(onec1), f"mixed grids in one package: {suffixes}"
        R.CROSS_NEEDS_LAT = True
        return cross_lap_oc2_c1
    oned = [bool(x) and _col(x).endswith("_1deglap") for x in suffixes if x is not None]
    if any(oned):
        assert all(oned), f"mixed grids in one package: {suffixes}"
        R.CROSS_NEEDS_LAT = True
        return cross_lap_oc2
    lap = [bool(x) and _col(x).endswith("_lap") for x in suffixes if x is not None]
    if any(lap):
        assert all(lap), f"mixed curvature columns in one package: {suffixes}"
        R.CROSS_NEEDS_LAT = True
        return cross_lap
    return cross_tanh


POOLED_HIGH = {"_hw2curvtanh100pooled"}
# a high band fitted on SOUTHERN rows only. Its normalisation must come from the southern cache, not
# the northern one, so it gets its own set rather than sharing the pooled path.
SOUTH_ONLY_HIGH = {"_hw2curvtanh100southtaper", "_hw2curvtanh100southflat"}


def load(lowmid_suffix, high_suffix, mid_suffix=None):
    """The high band's cache follows its checkpoint: any *highwide* high band was trained on the
    widened [0.65,1] cache and must be normalised with that cache's statistics."""
    models, norms = {}, {}
    for b, (cls, pooled, fs, ck) in BANDS.items():
        suffix = (high_suffix if b == "high"
                  else (mid_suffix if (b == "mid" and mid_suffix) else lowmid_suffix))
        # A high band trained WITHOUT the ocean-temperature column is one input narrower than this
        # table's feature set, and the mismatch surfaces as a state_dict shape error rather than
        # anything legible. The band says so in its checkpoint name, exactly as a tosindicator band
        # declares its own form.
        if b == "high" and "_notos" in suffix:
            fs = fs.replace("+sst", "")
        cache = ROOT / LOWMID_CACHE_FOR(suffix)
        if pooled:
            tr, _, _, _ = L.make_pooled_loaders(str(cache / f"north_train_{b}band_rld_tdps_gradbasis.npz"),
                                                str(cache / f"south_train_{b}band_rld_tdps_gradbasis.npz"),
                                                str(cache / f"north_val_{b}band_rld_tdps_gradbasis.npz"),
                                                str(cache / f"south_val_{b}band_rld_tdps_gradbasis.npz"),
                                                feature_set=fs, normalize_phys=True, batch_size=L.BATCH_SIZE, use_cross=True)
        else:
            hc = ROOT / HIGH_CACHE_FOR(suffix)
            if suffix in SOUTH_ONLY_HIGH:
                tr, _, _, _ = L.make_loaders(str(hc / "south_train_highband_rld_gradbasis.npz"),
                                             str(hc / "south_val_highband_rld_gradbasis.npz"),
                                             feature_set=fs, normalize_phys=True,
                                             batch_size=L.BATCH_SIZE, use_cross=True)
            elif suffix in POOLED_HIGH:
                tr, _, _, _ = L.make_pooled_loaders(
                    str(hc / "north_train_highband_rld_gradbasis.npz"),
                    str(hc / "south_train_highband_rld_gradbasis.npz"),
                    str(hc / "north_val_highband_rld_gradbasis.npz"),
                    str(hc / "south_val_highband_rld_gradbasis.npz"),
                    feature_set=fs, normalize_phys=True, batch_size=L.BATCH_SIZE, use_cross=True)
            else:
                tr, _, _, _ = L.make_loaders(str(hc / "north_train_highband_rld_gradbasis.npz"),
                                             str(hc / "north_val_highband_rld_gradbasis.npz"),
                                             feature_set=fs, normalize_phys=True, batch_size=L.BATCH_SIZE, use_cross=True)
        ck_path = R.CKPT_DIR / (ck + suffix) / "best.pt"
        _w = 64
        if ck_path.exists():
            _sd = torch.load(ck_path, map_location="cpu", weights_only=False)["model_state"]
            _w = int(_sd["backbone.0.weight"].shape[0])      # width from the checkpoint, not assumed
        # The ocean-temperature column's form is part of the input contract, so it has to reach
        # rollout_lib's feature builder the same way the normalisation statistics do, and it makes
        # the band one input wider than its cache. The band that carries it says so in its
        # checkpoint name, which is also what the exported package declares in tos_column.txt.
        _tosind = "_tosindicator" in suffix
        _nrm_tos = {}
        if _tosind:
            _s = float(suffix.split("_tosindicator", 1)[1].split("_", 1)[0])
            _nrm_tos = dict(tos_form="indicator", tos_centre=271.46, tos_scale=_s, tos_tol=1e-3)
        kw = dict(in_dim=tr.X.shape[1] + (1 if _tosind else 0), hidden=_w, depth=4,
                  tau_floor=L.TAU_FLOOR, dt=L.DT, history_h=tr.history_h, mom_hidden=16)
        ckpt_dir = R.CKPT_DIR / (ck + suffix)
        if not (ckpt_dir / "best.pt").exists():
            raise FileNotFoundError(str(ckpt_dir / "best.pt"))
        _state = torch.load(ckpt_dir / "best.pt", map_location=L.DEVICE, weights_only=False)["model_state"]
        # A low band with a learned gate unit is read off the CHECKPOINT rather than named in the
        # suffix, so nothing has to be passed through from the caller. The gate then lives inside
        # the band's own forward, which means the external threshold must be OFF for such a band:
        # pass low_deadband=0 to the rollout, or the gate is applied twice. Constructing the model
        # without this would make load_state_dict reject the gate_head.* keys, which is the loud
        # failure; silently dropping the gate would be the quiet one.
        if cls is L.ChangeGateClassifier and "gate_head.weight" in _state:
            kw["gate_head"] = True
            print(f"[{b}] checkpoint carries a gate unit: gate_head=True, "
                  f"the external change gate must be disabled")
        m = (cls(**kw) if cls is L.ChangeGateClassifier else cls(dropout=0.0, **kw)).to(L.DEVICE)
        m.load_state_dict(_state)
        m.eval()
        # An inference-time branch-sharpening diagnostic lived here (a temperature on the
        # increase/decrease logit). It is not shipped: it changed no weights and was only
        # ever used to show that the marginal zone over-amplifies in both directions.
        models[b], norms[b] = m, dict(mean=tr.mean, std=tr.std, rld_mean=tr.rld_mean, rld_std=tr.rld_std,
                                      tdps_mean=tr.tdps_mean, tdps_std=tr.tdps_std, cross_mean=tr.cross_mean,
                                      cross_std=tr.cross_std, feature_set=fs, cross_cols=None, **_nrm_tos)
    return models, norms


def main():
    wanted = sys.argv[1:] or list(SETS)

    R.cross_diff_2d = cross_truegrad
    R.build_blocked_fields_2deg = (lambda f, h, **kw: _orig(f, h, **{**kw, "spatial_sigma": 0.0, "spatial_block": 1}))
    ctx = R.make_rollout_context(R.collect_processed_files(YEARS), R.PROCESSED_DIR / f"processed_{SEED}.nc", "north")
    R.build_blocked_fields_2deg = _orig

    lat = np.asarray(ctx["lat_coarse"]); vm = ctx["valid_mask_final"]
    nb = ctx["n_blocks"]
    melt = [k for k in range(nb) if 7 <= (((k % 73) * 5) // 30) + 1 <= 10]     # Jul-Oct blocks
    cell = vm & (lat[:, None] >= LAT_MIN)
    print(f"context: {nb} blocks, {len(melt)} melt-season blocks, "
          f"{int(cell.sum())} ocean cells >= {LAT_MIN:.0f}N", flush=True)

    fields = {"ERA5": ctx["blocked"]["siconc"]}
    for name in wanted:
        spec = SETS[name]
        lm, mid_s, hi, gate = (spec[0], spec[1], spec[2], spec[3]) if len(spec) == 4 else (spec[0], None, spec[1], spec[2])
        # The cross builder belongs to the SET, not to the battery: a `_lap` package carries a
        # three-column operator and the pre-lap sets carry two, so the array has to be built the
        # way the set's own normalisation expects. cross_for reads that off the suffixes and sets
        # CROSS_NEEDS_LAT itself; the pre-lap assignment above is left in place so every earlier
        # battery stays reproducible.
        if any(x is not None and x.endswith("_lap") for x in (lm, mid_s, hi)):
            R.cross_diff_2d = cross_for(lm, mid_s, hi)
        try:
            models, norms = load(lm, hi, mid_s)
        except FileNotFoundError as e:
            print(f"[skip] {name}: missing {e}", flush=True)
            continue
        roll, corr, _ = R.run_rollout(ctx, 0, models, norms, "north", recalibrate=False, **gate)
        fields[name] = roll
        print(f"[done] {name}: rollout CORR {corr:.5f}", flush=True)

    print(f"\n>= {LAT_MIN:.0f}N, melt-season blocks (Jul-Oct), free 1-degree rollout")
    print(f"  {'field':>12s} | {'mean SIC':>8s} {'min SIC':>8s} | {'% < 0.5':>8s} {'% < 0.8':>8s} {'% < 0.9':>8s}")
    for name, F in fields.items():
        v = F[np.ix_(melt, np.ones(F.shape[1], bool), np.ones(F.shape[2], bool))][:, cell]
        v = v[np.isfinite(v)]
        print(f"  {name:>12s} | {v.mean():8.4f} {v.min():8.4f} | "
              f"{100*(v < 0.5).mean():8.3f} {100*(v < 0.8).mean():8.3f} {100*(v < 0.9).mean():8.3f}")

    print(f"\n>= {LAT_MIN:.0f}N, whole period (drift check)")
    print(f"  {'field':>12s} | {'mean SIC':>8s} {'% < 0.5':>8s}")
    for name, F in fields.items():
        v = F[:, cell]; v = v[np.isfinite(v)]
        print(f"  {name:>12s} | {v.mean():8.4f} {100*(v < 0.5).mean():8.3f}")

    print("\nCENTRAL_PACK_ROLLOUT_DONE")


if __name__ == "__main__":
    main()
