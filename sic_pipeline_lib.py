"""
Reconstructed, PERSISTENT (not scratchpad -- see project memory on why) shared library for the SIC
tendency modeling project: model classes, feature builder, dataset chain, cache builder, and a
plain (no-monotonicity) training loop, reconstructed verbatim from Modeltry21_spatial2deg_moe.ipynb
(cache builder) and Modeltry22_3way_blend_laplacian_diffusion.ipynb (models/dataset/feature-builder)
after the original scratchpad module (`doy_sin_ablation_local.py`) this session had been using was
lost to scratchpad cleanup between turns. Verified against real production checkpoints/caches
before being trusted for new work -- see verify_sic_pipeline_lib.py.

Extended (additively) with support for "rld" (downward-only longwave), appended as raw column 8
(X_raw layout: [sic,tos,rsds,rls,wind,tas,doy_sin,doy_cos,rld]), matching the same "append as a new
trailing column, own separate normalization stats" pattern already used for tdps earlier this
project -- existing 8-column (no rld) caches/checkpoints are completely unaffected.
"""
from pathlib import Path
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import Dataset, DataLoader


# [2026-11-25] Input statistics are accumulated in float64.
#
# These are the statistics the bands are TRAINED with and the ones the exporters write into
# norm_mean.bin / norm_std.bin, so they are also the statistics the coupled model deploys with.
# They used to be reduced over a float32 array. numpy's two-pass algorithm is stable in the
# ordinary case and every column was right to 0.02% -- except the ocean temperature under ice,
# which is nearly constant: at the row counts used here its standard deviation came out 1.27x
# too large for the shipped unified mid band, 1.95x for the southern mid cache, 47x for the
# northern high cache and 18x for the one-degree union, and the error grows with row count.
# Only the accumulation order changes; the data do not, and the stored dtype does not.
#
# The shipped checkpoints were fitted with the old reduction, so set STABLE_STATS = False (or
# SIC_LEGACY_STATS=1 in the environment) to reproduce them bit-for-bit.
STABLE_STATS = os.environ.get("SIC_LEGACY_STATS", "") == ""


def _stats64(A, axis=None):
    """Mean and standard deviation accumulated in float64, returned as float32."""
    A = np.asarray(A)
    if STABLE_STATS:
        A = A.astype(np.float64)
    mean = A.mean(axis=axis)
    std = np.maximum(A.std(axis=axis), 1e-6)
    if axis is None:
        return float(mean), float(std)
    return mean.astype(np.float32), std.astype(np.float32)

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))

SEED = 42
EPOCHS = 40
BATCH_SIZE = 6000
LR = 1e-3
WEIGHT_DECAY = 1e-4
TAU_FLOOR = 1.0
DT = 5.0
HISTORY_H = 3


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# Feature resolution / normalization
# ---------------------------------------------------------------------------
FEATURE_ORDER = ["siconc", "tos", "rsds", "rls", "sfcwind", "tas", "doy_sin", "doy_cos", "rld", "tdps"]
FEATURE_TO_COL = {name: i for i, name in enumerate(FEATURE_ORDER)}


def resolve_feature_set(feature_set):
    if isinstance(feature_set, str):
        key = feature_set.lower().strip()
        feats = [x.strip() for x in key.split("+") if x.strip()]
    else:
        feats = [str(x).lower().strip() for x in feature_set]
    out = []
    seen = set()
    for f in feats:
        if f in ("sic", "siconc"):
            f = "siconc"
        if f in ("sst", "tos"):
            f = "tos"
        if f in ("wind", "sfcwind", "speed"):
            f = "sfcwind"
        if f in ("t2m", "tas"):
            f = "tas"
        if f not in FEATURE_TO_COL and f not in ("doy_frac", "radsum"):
            raise ValueError(f"Unknown feature {f!r}")
        if f not in seen:
            out.append(f)
            seen.add(f)
    return out


def build_feature_matrix_from_raw(X_raw, feature_set="all", normalize_phys=True, mean=None, std=None,
                                   radsum_mean=None, radsum_std=None, rld_mean=None, rld_std=None,
                                   tdps_mean=None, tdps_std=None):
    feats = resolve_feature_set(feature_set)
    cols = []
    for f in feats:
        if f == "siconc":
            col = X_raw[:, 0]
            if normalize_phys and mean is not None: col = (col - mean[0]) / max(std[0], 1e-6)
        elif f == "tos":
            col = X_raw[:, 1]
            if normalize_phys and mean is not None: col = (col - mean[1]) / max(std[1], 1e-6)
        elif f == "rsds":
            col = X_raw[:, 2]
            if normalize_phys and mean is not None: col = (col - mean[2]) / max(std[2], 1e-6)
        elif f == "rls":
            col = X_raw[:, 3]
            if normalize_phys and mean is not None: col = (col - mean[3]) / max(std[3], 1e-6)
        elif f == "radsum":
            col = X_raw[:, 2] + X_raw[:, 3]
            if normalize_phys and radsum_mean is not None: col = (col - radsum_mean) / max(radsum_std, 1e-6)
        elif f == "sfcwind":
            col = X_raw[:, 4]
            if normalize_phys and mean is not None: col = (col - mean[4]) / max(std[4], 1e-6)
        elif f == "tas":
            col = X_raw[:, 5]
            if normalize_phys and mean is not None: col = (col - mean[5]) / max(std[5], 1e-6)
        elif f == "doy_sin":
            col = X_raw[:, 6]
        elif f == "doy_cos":
            col = X_raw[:, 7]
        elif f == "doy_frac":
            phase = np.mod(np.arctan2(X_raw[:, 6], X_raw[:, 7]), 2.0 * np.pi)
            col = phase / (2.0 * np.pi)
        elif f == "rld":
            # rld, when present, always immediately follows doy_cos (raw col 8) regardless of
            # whether tdps also follows it -- see build_cache_v2.py's concat order.
            col = X_raw[:, 8]
            if normalize_phys and rld_mean is not None: col = (col - rld_mean) / max(rld_std, 1e-6)
        elif f == "tdps":
            # tdps, when present, is always the LAST raw column -- col 9 if rld is also present
            # (rld then tdps), col 8 if not (tdps alone right after doy_cos). Do not hardcode 9:
            # a tdps-without-rld cache (e.g. an rls-based control built for a fair rld-vs-rls mono
            # comparison) has tdps at col 8, and hardcoding 9 silently reads into rld's column /
            # out of bounds instead.
            col = X_raw[:, X_raw.shape[1] - 1]
            if normalize_phys and tdps_mean is not None: col = (col - tdps_mean) / max(tdps_std, 1e-6)
        else:
            raise ValueError(f"Unknown feature {f!r}")
        cols.append(np.asarray(col, dtype=np.float32))
    return np.stack(cols, axis=1).astype(np.float32), feats


# ---------------------------------------------------------------------------
# Dataset chain (verbatim from Modeltry22, extended for optional rld normalization)
# ---------------------------------------------------------------------------
class RelaxationRolloutMultiHistDataset(Dataset):
    def __init__(self, cache_path, feature_set="all", normalize_phys=True, indices=None, override_stats=None):
        cache = np.load(cache_path, allow_pickle=True)
        X_raw = cache["X"].astype(np.float32)
        y_cache = cache["y"].astype(np.float32)
        ocean = cache["ocean"].astype(np.float32)
        X_future_raw = cache["X_future"].astype(np.float32)
        sic_hist_raw = cache["sic_hist"].astype(np.float32)

        if indices is not None:
            X_raw, y_cache, ocean = X_raw[indices], y_cache[indices], ocean[indices]
            X_future_raw, sic_hist_raw = X_future_raw[indices], sic_hist_raw[indices]

        self.base_target_stats = (float(cache["y_mean"]), float(cache["y_std"]))
        # [2026-11-25] This path takes the statistics the CACHE FILE carries, which for every cache
        # built before stable_std were reduced over a float32 array -- the northern high band's tos
        # standard deviation is 47x too large there. Recompute them from the cache's own X instead,
        # in float64, which is what a rebuilt cache would hold. It is deliberately the FULL array
        # and not the `indices` subset above, so a subset still carries the whole cache's statistics
        # exactly as the stored ones did. `std_float64` is present on caches built after the fix.
        if STABLE_STATS:
            self.mean, self.std = _stats64(cache["X"][:, :6], axis=0)
        else:
            self.mean = cache["mean"].astype(np.float32)
            self.std = cache["std"].astype(np.float32)
        # [2026-09-24] override_stats may now also carry "mean"/"std" (the 6 base physical columns)
        # and "base_target_stats", matching what PooledRelaxationDataset has always accepted. Needed
        # because those must be applied BEFORE build_feature_matrix_from_raw runs below -- assigning
        # ds.mean after construction (as make_loaders does) does not rebuild the already-normalized
        # X. Purely additive: absent keys leave the cache's own statistics in place, so every
        # existing caller is bit-for-bit unchanged. Motivated by the cross-resolution transfer test,
        # where a 1-degree evaluation cache must be served with the 2-degree training statistics.
        if override_stats is not None:
            if override_stats.get("mean") is not None:
                self.mean = np.asarray(override_stats["mean"], dtype=np.float32)
                self.std = np.asarray(override_stats["std"], dtype=np.float32)
            if override_stats.get("base_target_stats") is not None:
                cache_target_stats = self.base_target_stats
                self.base_target_stats = override_stats["base_target_stats"]
            else:
                cache_target_stats = None
        else:
            cache_target_stats = None
        self.sic_raw = X_raw[:, 0].astype(np.float32)
        self.tos_raw = X_raw[:, 1].astype(np.float32)
        self.ocean = ocean.astype(np.float32)
        self.X_future_raw = X_future_raw
        self.sic_hist = sic_hist_raw
        self.history_h = sic_hist_raw.shape[1]

        feats = resolve_feature_set(feature_set)
        # Read the explicit flags the cache was built with -- do NOT infer rld/tdps presence from
        # column count alone: a 9-column cache is ambiguous (could be "+rld, no tdps" like a
        # highband cache, or "no rld, +tdps" like an rls-based control built for a fair mono
        # comparison), and inferring wrong silently reads tdps data as if it were rld or vice versa.
        has_rld = bool(cache["include_rld"]) if "include_rld" in cache else X_raw.shape[1] > 8
        has_tdps = bool(cache["include_tdps"]) if "include_tdps" in cache else X_raw.shape[1] > 9
        tdps_col = X_raw.shape[1] - 1  # tdps, when present, is always the last raw column

        if override_stats is not None:
            self.radsum_mean = override_stats.get("radsum_mean")
            self.radsum_std = override_stats.get("radsum_std")
            self.rld_mean = override_stats.get("rld_mean")
            self.rld_std = override_stats.get("rld_std")
            self.tdps_mean = override_stats.get("tdps_mean")
            self.tdps_std = override_stats.get("tdps_std")
        else:
            self.radsum_mean = None; self.radsum_std = None
            if "radsum" in feats:
                radsum_all = (X_raw[:, 2] + X_raw[:, 3]).astype(np.float32)
                self.radsum_mean = float(radsum_all.mean())
                self.radsum_std = float(max(radsum_all.std(), 1e-6))
            self.rld_mean = None; self.rld_std = None
            if "rld" in feats and has_rld:
                rld_all = X_raw[:, 8].astype(np.float32)
                self.rld_mean = float(rld_all.mean())
                self.rld_std = float(max(rld_all.std(), 1e-6))
            self.tdps_mean = None; self.tdps_std = None
            if "tdps" in feats and has_tdps:
                # matches the established convention from hemisphere_unification_with_tdps_test.ipynb:
                # tdps norm stats computed from the SHIFTED (block t+1) values specifically, unlike
                # every other base feature's stats (which come from X_raw / current-block) -- this
                # is what the ShiftedForcingNoTos overwrite below actually feeds the model at train
                # time, so the stats should match that distribution, not the raw/current-block one.
                tdps_shifted = X_future_raw[:, 0, tdps_col].astype(np.float32)
                self.tdps_mean = float(tdps_shifted.mean())
                self.tdps_std = float(max(tdps_shifted.std(), 1e-6))

        self.X, self.feature_names = build_feature_matrix_from_raw(
            X_raw, feature_set=feature_set, normalize_phys=normalize_phys,
            mean=self.mean, std=self.std, radsum_mean=self.radsum_mean, radsum_std=self.radsum_std,
            rld_mean=self.rld_mean, rld_std=self.rld_std, tdps_mean=self.tdps_mean, tdps_std=self.tdps_std,
        )
        self.y = y_cache.astype(np.float32)
        if cache_target_stats is not None:
            # y is stored normalized by the CACHE's own (y_mean, y_std); convert back to physical
            # units and re-normalize with the overriding (training) statistics, exactly as
            # make_loaders does after the fact. See the 2026-09-18 note there.
            c_mean, c_std = cache_target_stats
            o_mean, o_std = self.base_target_stats
            self.y = ((self.y * c_std + c_mean - o_mean) / o_std).astype(np.float32)

        K = X_future_raw.shape[1]
        n_feat = len(self.feature_names)
        X_future_norm = np.zeros((X_future_raw.shape[0], K, n_feat), dtype=np.float32)
        for k in range(K):
            X_future_norm[:, k, :], _ = build_feature_matrix_from_raw(
                X_future_raw[:, k, :], feature_set=feature_set, normalize_phys=normalize_phys,
                mean=self.mean, std=self.std, radsum_mean=self.radsum_mean, radsum_std=self.radsum_std,
                rld_mean=self.rld_mean, rld_std=self.rld_std, tdps_mean=self.tdps_mean, tdps_std=self.tdps_std,
            )
        self.X_future = X_future_norm

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return (torch.from_numpy(self.X[idx]).float(), torch.tensor(self.y[idx], dtype=torch.float32),
                torch.tensor(self.ocean[idx], dtype=torch.float32), torch.tensor(self.sic_raw[idx], dtype=torch.float32),
                torch.tensor(self.tos_raw[idx], dtype=torch.float32), torch.from_numpy(self.sic_hist[idx]).float(),
                torch.from_numpy(self.X_future[idx]).float(), torch.from_numpy(self.X_future_raw[idx]).float())


CROSS_COL_NAMES = ["cross_latprev", "cross_latnext", "cross_lonprev", "cross_lonnext"]  # [N, S, W, E]
# a gradient-basis cache stores 2 columns [(N-S)/2, (W-E)/2], or 3 with the zonal curvature
# (W+E)/2 - C appended (build_cache_v2.py's curvature_cross). Names are labels only -- nothing
# downstream indexes cross columns by name -- but they should not read as raw neighbour columns.
CROSS_BASIS_NAMES = {2: ["cross_grad_ns", "cross_grad_we"],
                     3: ["cross_grad_ns", "cross_grad_we", "cross_curv_we"]}


class RelaxationRolloutMultiHistCrossDataset(RelaxationRolloutMultiHistDataset):
    def __init__(self, cache_path, feature_set="all", normalize_phys=True, indices=None, use_cross=True,
                 cross_cols=None, override_stats=None, override_cross=None):
        """cross_cols: optional list of indices into the cache's 4-wide sic_cross_diff array
        ([0]=latprev/N, [1]=latnext/S, [2]=lonprev/W, [3]=lonnext/E) to select a SUBSET of cross-
        neighbor directions -- e.g. cross_cols=[2,3] keeps only east/west, dropping north/south.
        None (default) keeps all 4, matching every prior experiment's behavior unchanged. Added to
        test the client's hypothesis that north/south cross-neighbor inputs specifically cause the
        online "spoke" streaking pattern (meridional neighbors become highly distorted/redundant
        near the pole on a lat/lon grid) -- see project memory."""
        super().__init__(cache_path, feature_set=feature_set, normalize_phys=normalize_phys, indices=indices, override_stats=override_stats)
        self.use_cross = bool(use_cross)
        self.cross_cols = cross_cols
        cache = np.load(cache_path, allow_pickle=True)
        cross_raw = cache["sic_cross_diff"].astype(np.float32)
        if cross_cols is not None:
            cross_raw = cross_raw[:, cross_cols]
        if indices is not None:
            cross_raw = cross_raw[indices]
        if override_cross is not None:
            self.cross_mean = override_cross["mean"]
            self.cross_std = override_cross["std"]
        else:
            self.cross_mean, self.cross_std = _stats64(cross_raw, axis=0)
        cross_norm = ((cross_raw - self.cross_mean) / self.cross_std).astype(np.float32)
        if self.use_cross:
            self.X = np.concatenate([self.X, cross_norm], axis=1).astype(np.float32)
            n_cross = cross_norm.shape[1]
            zeros_future = np.zeros((self.X_future.shape[0], self.X_future.shape[1], n_cross), dtype=np.float32)
            self.X_future = np.concatenate([self.X_future, zeros_future], axis=2).astype(np.float32)
            names = ([CROSS_COL_NAMES[i] for i in cross_cols] if cross_cols is not None
                     else CROSS_BASIS_NAMES.get(n_cross, CROSS_COL_NAMES[:n_cross]))
            self.feature_names = self.feature_names + names


class RelaxationRolloutMultiHistCrossShiftedForcingNoTosDataset(RelaxationRolloutMultiHistCrossDataset):
    """Overwrites every feature column except siconc/tos with the block-(t+1) ("shifted forcing")
    value -- this is the convention every production checkpoint is actually trained under (see
    project memory: this was the root cause of a previously long-open CORR discrepancy)."""
    def __init__(self, cache_path, feature_set="all", normalize_phys=True, indices=None, use_cross=True,
                 cross_cols=None, override_stats=None, override_cross=None):
        super().__init__(cache_path, feature_set=feature_set, normalize_phys=normalize_phys, indices=indices,
                          use_cross=use_cross, cross_cols=cross_cols, override_stats=override_stats, override_cross=override_cross)
        future0_raw = self.X_future_raw[:, 0, :]
        future0_norm, base_feat_names = build_feature_matrix_from_raw(
            future0_raw, feature_set=feature_set, normalize_phys=normalize_phys,
            mean=self.mean, std=self.std, radsum_mean=self.radsum_mean, radsum_std=self.radsum_std,
            rld_mean=self.rld_mean, rld_std=self.rld_std, tdps_mean=self.tdps_mean, tdps_std=self.tdps_std,
        )
        sic_idx = base_feat_names.index("siconc")
        # tos_idx only EXCLUDES tos from the forcing shift, so a feature set without it has nothing
        # to exclude. -1 never matches a real index and leaves every existing call identical.
        tos_idx = base_feat_names.index("tos") if "tos" in base_feat_names else -1
        for i in range(len(base_feat_names)):
            if i == sic_idx or i == tos_idx:
                continue
            self.X[:, i] = future0_norm[:, i]


def make_loaders(train_cache_path, val_cache_path, feature_set="all", normalize_phys=True, batch_size=BATCH_SIZE, use_cross=True, cross_cols=None, val_stats_after=False):
    train_ds = RelaxationRolloutMultiHistCrossShiftedForcingNoTosDataset(train_cache_path, feature_set=feature_set, normalize_phys=normalize_phys, use_cross=use_cross, cross_cols=cross_cols)
    override_stats = dict(radsum_mean=train_ds.radsum_mean, radsum_std=train_ds.radsum_std, rld_mean=train_ds.rld_mean, rld_std=train_ds.rld_std,
                           tdps_mean=train_ds.tdps_mean, tdps_std=train_ds.tdps_std)
    override_cross = dict(mean=train_ds.cross_mean, std=train_ds.cross_std)
    # The base mean/std must be in place BEFORE the dataset normalizes its X, not relabelled
    # afterward: `self.X` is built in __init__, so assigning `val_ds.mean` on the way out left val's
    # six base columns (siconc, tos, rsds, rls, sfcwind, tas) scaled by the VAL cache's own
    # statistics while everything downstream -- the model, the penalty perturbations, the
    # un-normalization in `collect_predictions` -- assumed TRAIN's. Measured on the high band: at
    # 2 degrees the two caches agree closely enough that the val objective moves by 0.0001 and val
    # CORR by 0.001, but at 1 degree the caches' tos statistics differ by a factor of 22 (train sd
    # 10.375, val sd 0.469, means 10.9 K apart, both corrupted by the float32 variance cancellation
    # in the cache builder), which pushed that column to +/-3.56 on val where training never saw it
    # past +/-1.22 and cost 0.14 of val CORR outright. `val_stats_after=True` reproduces the earlier
    # behaviour for a like-for-like comparison against a number recorded before this fix.
    if not val_stats_after:
        override_stats["mean"] = train_ds.mean
        override_stats["std"] = train_ds.std
    val_ds = RelaxationRolloutMultiHistCrossShiftedForcingNoTosDataset(val_cache_path, feature_set=feature_set, normalize_phys=normalize_phys, use_cross=use_cross, cross_cols=cross_cols, override_stats=override_stats, override_cross=override_cross)
    # val must also use TRAIN mean/std (not its own) -- production convention
    val_ds.mean = train_ds.mean; val_ds.std = train_ds.std
    # ...and the same must hold for the TARGET normalization (2026-09-18 fix). Previously only the
    # input stats above were overridden, so val's `y` stayed normalized by the VAL cache's own
    # (y_mean, y_std) while callers un-normalize with `train_ds.base_target_stats` -- an affine
    # distortion of the val targets (measured: train/val y_std ratio 0.90-1.06 across the caches in
    # this project, so a few % on absolute val RMSE, no effect on CORR, but it also biased the
    # val-loss used for best-epoch selection). `self.y` must be converted back to physical units
    # with the VAL cache's own stats first, then re-normalized with TRAIN's -- overriding
    # base_target_stats alone would only relabel the same inconsistency. The pooled path
    # (PooledRelaxationDataset) already did this correctly; only this single-dataset path (used by
    # the north-only high band) was affected.
    val_own_mean, val_own_std = val_ds.base_target_stats
    train_mean, train_std = train_ds.base_target_stats
    y_phys = val_ds.y.astype(np.float32) * val_own_std + val_own_mean
    val_ds.y = ((y_phys - train_mean) / train_std).astype(np.float32)
    val_ds.base_target_stats = train_ds.base_target_stats
    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, pin_memory=pin)
    return train_ds, val_ds, train_loader, val_loader


class PooledRelaxationDataset(Dataset):
    """Pools north+south raw samples with POOLED normalization stats (not per-hemisphere) -- the
    actual mechanism behind the adopted "hemisphere-unified" low/mid models (see project memory:
    hemisphere_unification_with_tdps_test.ipynb's PooledDatasetWithTdps, reconstructed here in the
    same persistent-library style as the rest of this file). Applies the same ShiftedForcingNoTos
    overwrite as the single-hemisphere dataset. Tracks `hemi_label` (0=north, 1=south) so a trained
    model can be evaluated separately per hemisphere afterward."""

    def __init__(self, north_cache_path, south_cache_path, feature_set="all", normalize_phys=True,
                 use_cross=True, cross_cols=None, override_stats=None, override_cross=None):
        """cross_cols: see RelaxationRolloutMultiHistCrossDataset's docstring -- optional subset of
        the 4 cross-neighbor directions ([0]=N,[1]=S,[2]=W,[3]=E), e.g. [2,3] for east/west only."""
        nc = np.load(north_cache_path, allow_pickle=True)
        sc = np.load(south_cache_path, allow_pickle=True)

        X_raw = np.concatenate([nc["X"].astype(np.float32), sc["X"].astype(np.float32)], axis=0)
        X_future_raw = np.concatenate([nc["X_future"].astype(np.float32), sc["X_future"].astype(np.float32)], axis=0)
        y_n = nc["y"].astype(np.float32) * float(nc["y_std"]) + float(nc["y_mean"])
        y_s = sc["y"].astype(np.float32) * float(sc["y_std"]) + float(sc["y_mean"])
        y_phys = np.concatenate([y_n, y_s], axis=0)
        ocean = np.concatenate([nc["ocean"].astype(np.float32), sc["ocean"].astype(np.float32)], axis=0)
        sic_hist = np.concatenate([nc["sic_hist"].astype(np.float32), sc["sic_hist"].astype(np.float32)], axis=0)
        cross_raw = np.concatenate([nc["sic_cross_diff"].astype(np.float32), sc["sic_cross_diff"].astype(np.float32)], axis=0)
        if cross_cols is not None:
            cross_raw = cross_raw[:, cross_cols]
        self.cross_cols = cross_cols
        self.hemi_label = np.array([0] * len(nc["X"]) + [1] * len(sc["X"]))

        self.sic_raw = X_raw[:, 0].astype(np.float32)
        self.tos_raw = X_raw[:, 1].astype(np.float32)
        self.ocean = ocean
        self.X_future_raw = X_future_raw
        self.sic_hist = sic_hist
        self.history_h = sic_hist.shape[1]

        feats = resolve_feature_set(feature_set)
        # See RelaxationRolloutMultiHistDataset's identical comment: a 9-column cache is ambiguous
        # (+rld-no-tdps vs no-rld-+tdps) -- read the explicit flags, don't infer from column count.
        # Both caches must agree (pooling north+south of mismatched flags would silently misalign
        # columns), so assert rather than silently pick one.
        has_rld_n = bool(nc["include_rld"]) if "include_rld" in nc else X_raw.shape[1] > 8
        has_rld_s = bool(sc["include_rld"]) if "include_rld" in sc else X_raw.shape[1] > 8
        has_tdps_n = bool(nc["include_tdps"]) if "include_tdps" in nc else X_raw.shape[1] > 9
        has_tdps_s = bool(sc["include_tdps"]) if "include_tdps" in sc else X_raw.shape[1] > 9
        assert has_rld_n == has_rld_s and has_tdps_n == has_tdps_s, \
            "north/south cache include_rld/include_tdps flags disagree -- cannot pool mismatched column layouts"
        has_rld, has_tdps = has_rld_n, has_tdps_n
        tdps_col = X_raw.shape[1] - 1  # tdps, when present, is always the last raw column

        if override_stats is not None:
            self.mean = override_stats["mean"]; self.std = override_stats["std"]
            self.base_target_stats = override_stats["base_target_stats"]
            self.radsum_mean = override_stats["radsum_mean"]; self.radsum_std = override_stats["radsum_std"]
            self.rld_mean = override_stats["rld_mean"]; self.rld_std = override_stats["rld_std"]
            self.tdps_mean = override_stats["tdps_mean"]; self.tdps_std = override_stats["tdps_std"]
        else:
            self.mean, self.std = _stats64(X_raw[:, :6], axis=0)
            self.base_target_stats = _stats64(y_phys)
            self.radsum_mean = self.radsum_std = None
            if "radsum" in feats:
                radsum_all = (X_raw[:, 2] + X_raw[:, 3]).astype(np.float32)
                self.radsum_mean, self.radsum_std = _stats64(radsum_all)
            self.rld_mean = self.rld_std = None
            if "rld" in feats and has_rld:
                rld_all = X_raw[:, 8].astype(np.float32)
                self.rld_mean, self.rld_std = _stats64(rld_all)
            self.tdps_mean = self.tdps_std = None
            if "tdps" in feats and has_tdps:
                tdps_shifted = X_future_raw[:, 0, tdps_col].astype(np.float32)
                self.tdps_mean, self.tdps_std = _stats64(tdps_shifted)

        self.X, self.feature_names = build_feature_matrix_from_raw(
            X_raw, feature_set=feature_set, normalize_phys=normalize_phys,
            mean=self.mean, std=self.std, radsum_mean=self.radsum_mean, radsum_std=self.radsum_std,
            rld_mean=self.rld_mean, rld_std=self.rld_std, tdps_mean=self.tdps_mean, tdps_std=self.tdps_std,
        )

        if override_cross is None:
            self.cross_mean, self.cross_std = _stats64(cross_raw, axis=0)
        else:
            self.cross_mean = override_cross["mean"]; self.cross_std = override_cross["std"]
        self.use_cross = bool(use_cross)
        if self.use_cross:
            cross_norm = ((cross_raw - self.cross_mean) / self.cross_std).astype(np.float32)
            self.X = np.concatenate([self.X, cross_norm], axis=1).astype(np.float32)
            names = ([CROSS_COL_NAMES[i] for i in cross_cols] if cross_cols is not None
                     else CROSS_BASIS_NAMES.get(cross_norm.shape[1], CROSS_COL_NAMES[:cross_norm.shape[1]]))
            self.feature_names = self.feature_names + names

        # build normalized X_future (K rollout steps) the same way as the single-hemisphere dataset,
        # using the SAME pooled stats -- needed for the K-step rollout loss term in run_epoch
        base_feat_names = None
        K = X_future_raw.shape[1]
        X_future_norm = np.zeros((X_future_raw.shape[0], K, self.X.shape[1]), dtype=np.float32)
        for k in range(K):
            fk_norm, base_feat_names = build_feature_matrix_from_raw(
                X_future_raw[:, k, :], feature_set=feature_set, normalize_phys=normalize_phys,
                mean=self.mean, std=self.std, radsum_mean=self.radsum_mean, radsum_std=self.radsum_std,
                rld_mean=self.rld_mean, rld_std=self.rld_std, tdps_mean=self.tdps_mean, tdps_std=self.tdps_std,
            )
            if self.use_cross:
                # derive from the actual stored cross_mean width, not a hardcoded fallback -- robust
                # to any cross-feature-count variant (4 raw directions, a cross_cols subset, or a
                # transformed basis like the 2-column gradient (N-S)/(W-E) representation)
                n_cross = len(self.cross_mean)
                zeros_cross = np.zeros((fk_norm.shape[0], n_cross), dtype=np.float32)
                fk_norm = np.concatenate([fk_norm, zeros_cross], axis=1)
            X_future_norm[:, k, :] = fk_norm
        self.X_future = X_future_norm

        # shifted-forcing-notos overwrite (same convention as the single-hemisphere dataset):
        # every column except siconc/tos gets the block-(t+1) value instead of the current-block one
        sic_idx = base_feat_names.index("siconc"); tos_idx = base_feat_names.index("tos")
        for i in range(len(base_feat_names)):
            if i in (sic_idx, tos_idx):
                continue
            self.X[:, i] = self.X_future[:, 0, i]

        out_mean, out_std = self.base_target_stats
        self.y = ((y_phys - out_mean) / out_std).astype(np.float32)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return (torch.from_numpy(self.X[idx]).float(), torch.tensor(self.y[idx], dtype=torch.float32),
                torch.tensor(self.ocean[idx], dtype=torch.float32), torch.tensor(self.sic_raw[idx], dtype=torch.float32),
                torch.tensor(self.tos_raw[idx], dtype=torch.float32), torch.from_numpy(self.sic_hist[idx]).float(),
                torch.from_numpy(self.X_future[idx]).float(), torch.from_numpy(self.X_future_raw[idx]).float())


def make_pooled_loaders(north_train, south_train, north_val, south_val, feature_set="all",
                         normalize_phys=True, batch_size=BATCH_SIZE, use_cross=True, cross_cols=None):
    train_ds = PooledRelaxationDataset(north_train, south_train, feature_set=feature_set, normalize_phys=normalize_phys, use_cross=use_cross, cross_cols=cross_cols)
    override_stats = dict(mean=train_ds.mean, std=train_ds.std, base_target_stats=train_ds.base_target_stats,
                           radsum_mean=train_ds.radsum_mean, radsum_std=train_ds.radsum_std,
                           rld_mean=train_ds.rld_mean, rld_std=train_ds.rld_std,
                           tdps_mean=train_ds.tdps_mean, tdps_std=train_ds.tdps_std)
    override_cross = dict(mean=train_ds.cross_mean, std=train_ds.cross_std)
    val_ds = PooledRelaxationDataset(north_val, south_val, feature_set=feature_set, normalize_phys=normalize_phys,
                                      use_cross=use_cross, cross_cols=cross_cols, override_stats=override_stats, override_cross=override_cross)
    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, pin_memory=pin)
    return train_ds, val_ds, train_loader, val_loader


# ---------------------------------------------------------------------------
# Models (verbatim from Modeltry22)
# ---------------------------------------------------------------------------
class RelaxationMoEClassifier(nn.Module):
    def __init__(self, in_dim, hidden=64, depth=4, dropout=0.0, tau_floor=1.0, dt=1.0, history_h=3, mom_hidden=16):
        super().__init__()
        layers = []
        d = int(in_dim)
        for _ in range(int(depth)):
            layers.append(nn.Linear(d, int(hidden))); layers.append(nn.GELU())
            if dropout > 0: layers.append(nn.Dropout(float(dropout)))
            d = int(hidden)
        self.backbone = nn.Sequential(*layers)
        self.momentum_mlp = nn.Sequential(nn.Linear(int(history_h), int(mom_hidden)), nn.GELU())
        combined_dim = d + int(mom_hidden)
        self.class_head = nn.Linear(combined_dim, 2)
        self.inc_head = nn.Linear(combined_dim, 1)
        self.dec_head = nn.Linear(combined_dim, 1)
        self.tau_inc_param = nn.Parameter(torch.zeros(1))
        self.tau_dec_param = nn.Parameter(torch.zeros(1))
        self.tau_floor = float(tau_floor)
        self.dt = float(dt)
        self.history_h = int(history_h)

    def forward(self, x, sic_raw, tos_raw, sic_hist):
        h = self.backbone(x)
        full_seq = torch.cat([sic_hist, sic_raw.unsqueeze(-1)], dim=-1)
        diffs = full_seq[:, 1:] - full_seq[:, :-1]
        mom_feat = self.momentum_mlp(diffs)
        combined = torch.cat([h, mom_feat], dim=-1)
        class_logits = self.class_head(combined)
        p = torch.softmax(class_logits, dim=-1)
        p_inc, p_dec = p[:, 0], p[:, 1]
        sic_eq_inc = sic_raw + (1.0 - sic_raw) * torch.sigmoid(self.inc_head(combined).squeeze(-1))
        sic_eq_dec = sic_raw * torch.sigmoid(self.dec_head(combined).squeeze(-1))
        tau_inc = self.tau_floor + F.softplus(self.tau_inc_param)
        tau_dec = self.tau_floor + F.softplus(self.tau_dec_param)
        decay_inc = torch.exp(-self.dt / tau_inc)
        decay_dec = torch.exp(-self.dt / tau_dec)
        tendency_inc = (sic_eq_inc - sic_raw) * (1.0 - decay_inc)
        tendency_dec = (sic_eq_dec - sic_raw) * (1.0 - decay_dec)
        tendency = p_inc * tendency_inc + p_dec * tendency_dec
        # The tendency is the only mixed quantity, and no equilibrium or timescale may be mixed:
        # the relaxation is not linear in (equilibrium, timescale), so a convex combination of the
        # branch equilibria together with one of the branch timescales does not return `tendency`
        # when substituted back, and is an equilibrium of nothing. The branch equilibria are the
        # meaningful objects; the contraction bound is stated on the update map, see
        # state_contraction_penalty. The two slots stay None so a caller wanting them fails loudly.
        return tendency, None, None, class_logits


def state_contraction_penalty(model, x, tos_raw, sic_col, sic_mean, sic_std, history_h,
                              sweep_lo=0.05, sweep_hi=0.95, widen=None):
    """The contraction bound on the five-day update map, stated exactly.

    The update is T(c) = c + y(c) at fixed forcing, so an equilibrium is a fixed point of T and a
    second stable state requires T to self-amplify somewhere, T'(c) > 1, which is y'(c) > 0. The
    penalty is therefore mean(relu(dy/dc)^2) with no reference to any equilibrium at all.

    The bound is deliberately on the tendency and not on an equilibrium. A mixture equilibrium
    would have to be a convex combination of the branch equilibria, which reconstructs the tendency
    only if the two branch rates coincide, so it is not an equilibrium of the map being bounded.
    dy/dc needs no such assumption.

    c is written into the normalised concentration column, into the raw concentration argument and
    into every history slot at once, so one autograd pass returns the TOTAL derivative, including
    the 1/std of the normalised column; holding the history at the steady value c makes the
    momentum differences vanish, which is what the fixed-point calculation assumes.

    Returns (penalty, violating_fraction). `widen` optionally maps the synthetic batch through a
    sampling widener before the forward pass.
    """
    b = x.shape[0]
    onehot = torch.zeros(x.shape[1], device=x.device)
    onehot[sic_col] = 1.0
    c = (sweep_lo + (sweep_hi - sweep_lo) * torch.rand(b, device=x.device)).requires_grad_(True)
    cn = ((c - sic_mean) / sic_std).unsqueeze(-1)
    xs = x.detach() * (1.0 - onehot) + cn * onehot
    if widen is not None:
        xs = widen(xs, b, x.device)
    hist = c.unsqueeze(-1).expand(b, int(history_h))
    tend, _, _, _ = model(xs, c, tos_raw, hist)
    dy, = torch.autograd.grad(tend.sum(), c, create_graph=True)
    return (torch.relu(dy) ** 2).mean(), float((dy > 0.0).float().mean().item())


def pooled_tos_ceiling(sic_raw, tos_raw, edges=None, targets=None):
    """The per-concentration upper edge of the training set's ocean temperature.

    With `targets` (the raw five-day tendency of each sample) the table is the warmest water at
    which GROWTH was ever observed in that concentration bin, which is the quantity a constraint on
    the tendency has to be stated against. Without it the table is the warmest water that appears at
    all, which is a far looser thing and, in a cache that keeps the open-ocean zero-ice points,
    useless: the lowest bin's edge is then +17.6 C because ice-free water that stays ice-free is
    part of the band, and no constraint built on it can fire anywhere the model is actually used.

    This is the same construction the coupled component's TOS_CEIL_* tables use -- the per-SIC-bin
    maximum tos over the training years, made monotone non-increasing in SIC -- but computed from
    whichever cache is actually being trained on, and POOLED over the hemispheres, because the band
    is pooled and carries no hemisphere input. Pooling takes the looser of the two edges, so the
    constraint built on it can never contradict either hemisphere's own data.

    Bins with no samples inherit the previous bin's value, so the table is defined on all of [0, 1]
    even for a band that only occupies a slice of it.
    """
    edges = np.asarray(TOS_CEIL_EDGES if edges is None else edges, dtype=np.float64)
    vals = np.full(len(edges), -np.inf)
    k = np.searchsorted(edges, np.asarray(sic_raw, dtype=np.float64), side="right")
    np.clip(k, 0, len(edges) - 1, out=k)
    grew = None if targets is None else (np.asarray(targets) > 0.0)
    for i in range(len(edges)):
        m = k == i
        if grew is not None:
            m = m & grew
        if m.any():
            vals[i] = float(np.asarray(tos_raw)[m].max())
    # A band occupies a slice of [0, 1], so the bins outside it are empty. Fill each from the
    # nearest bin that does have samples, in both directions: the table has to be defined
    # everywhere because the penalty indexes it by the sample's own concentration, and a band's
    # own samples all land inside its slice anyway.
    seen = -np.inf
    for i in range(len(vals) - 1, -1, -1):
        if np.isfinite(vals[i]):
            seen = vals[i]
        elif np.isfinite(seen):
            vals[i] = seen
    seen = -np.inf
    for i in range(len(vals)):
        if np.isfinite(vals[i]):
            seen = vals[i]
        elif np.isfinite(seen):
            vals[i] = seen
    for i in range(1, len(vals)):                 # monotone non-increasing in SIC
        vals[i] = min(vals[i], vals[i - 1])
    if not np.all(np.isfinite(vals)):
        raise ValueError("tos ceiling has empty bins and no sample to fill them from")
    return vals


TOS_CEIL_EDGES = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
                  0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 1.01]


def warm_ocean_penalty(model, x, sic_raw, sic_hist, tos_col, tos_mean, tos_std,
                       ceil_edges, ceil_vals, margin=0.25, span=12.0):
    """Water warmer than the training set ever was at this concentration must not grow ice.

    The coupled run that motivated this is the record: with the latitude limit lifted, the band ran
    over water the training set never contained -- up to +13 C in the Southern Ocean against a
    training maximum of +2.9 C -- and made a continuous veil of low-concentration ice there. The
    input-side clamp that had been hiding this (the component's tos ceiling) turned out not to be
    the cause: bounding how far it may clamp left the veil in place and slightly stronger, and cost
    the host its stability in the second year. The response to warm water is simply not in the
    learned function, because no training sample reaches that far, so it has to be asked for.

    The constraint is on the SIGN only. It says nothing about how much ice warm water should
    destroy, which the data cannot settle either; it says the tendency may not be positive there.

    Synthetic points are not optional here and their range is not a tuning knob: the whole defect
    lives outside the data, so a penalty evaluated on real points would be identically zero. Each
    sample keeps its own forcing, concentration and history and only the ocean column moves, which
    is what makes the constraint a statement about tos and not about the regime as a whole.
    """
    b = x.shape[0]
    onehot = torch.zeros(x.shape[1], device=x.device)
    onehot[tos_col] = 1.0
    edges = torch.as_tensor(ceil_edges, dtype=sic_raw.dtype, device=x.device)
    vals = torch.as_tensor(ceil_vals, dtype=x.dtype, device=x.device)
    k = torch.searchsorted(edges, sic_raw.detach().contiguous(), right=True).clamp(max=len(vals) - 1)
    t = vals[k] + margin + span * torch.rand(b, device=x.device, dtype=x.dtype)
    tn = ((t - tos_mean) / max(float(tos_std), 1e-6)).unsqueeze(-1)
    xs = x.detach() * (1.0 - onehot) + tn * onehot
    tend, _, _, _ = model(xs, sic_raw, t, sic_hist)
    return (torch.relu(tend) ** 2).mean(), float((tend > 0.0).float().mean().item())


class ChangeGateClassifier(nn.Module):
    """The low band. `gate_head` adds a learned soft gate on the increment.

    Without it, p_changed does double duty: it weights the increment here and is also the statistic
    the online component thresholds, and that threshold is a number the component has to carry.
    With it, a dedicated unit decides whether a point moves at all, its threshold and sharpness are
    trained, and both are folded into the unit's own weights when the band is exported --

        sigmoid((w_g . h + b_g - tau) / width)  ==  sigmoid(h . (w_g/width) + (b_g - tau)/width)

    -- so inference evaluates a bare sigmoid of one linear unit and carries no gate parameter at
    all. The fold is exact: the unit feeds nothing but the gate, so rescaling it cannot touch the
    increment's magnitude. Default off, so every existing checkpoint still loads and every script
    that does not ask for it is unchanged.
    """

    def __init__(self, in_dim, hidden=64, depth=4, tau_floor=1.0, dt=1.0, history_h=3, mom_hidden=16,
                 gate_head=False, gate_width_floor=0.05):
        super().__init__()
        layers = []
        d = int(in_dim)
        for _ in range(int(depth)):
            layers.append(nn.Linear(d, int(hidden))); layers.append(nn.GELU())
            d = int(hidden)
        self.backbone = nn.Sequential(*layers)
        self.momentum_mlp = nn.Sequential(nn.Linear(int(history_h), int(mom_hidden)), nn.GELU())
        combined_dim = d + int(mom_hidden)
        self.class_head = nn.Linear(combined_dim, 2)
        self.changed_head = nn.Linear(combined_dim, 1)
        self.tau_changed_param = nn.Parameter(torch.zeros(1))
        self.tau_floor = float(tau_floor); self.dt = float(dt); self.history_h = int(history_h)
        self.has_gate_head = bool(gate_head)
        self.gate_width_floor = float(gate_width_floor)
        if self.has_gate_head:
            self.gate_head = nn.Linear(combined_dim, 1)
            self.gate_tau = nn.Parameter(torch.zeros(1))
            self.gate_width_param = nn.Parameter(torch.zeros(1))

    def forward(self, x, sic_raw, tos_raw, sic_hist):
        h = self.backbone(x)
        full_seq = torch.cat([sic_hist, sic_raw.unsqueeze(-1)], dim=-1)
        diffs = full_seq[:, 1:] - full_seq[:, :-1]
        mom_feat = self.momentum_mlp(diffs)
        combined = torch.cat([h, mom_feat], dim=-1)
        class_logits = self.class_head(combined)
        p = torch.softmax(class_logits, dim=-1)
        p_unchanged, p_changed = p[:, 0], p[:, 1]
        sic_eq_changed = torch.sigmoid(self.changed_head(combined).squeeze(-1))
        tau_changed = self.tau_floor + F.softplus(self.tau_changed_param)
        decay = torch.exp(-self.dt / tau_changed)
        tendency_changed = (sic_eq_changed - sic_raw) * (1.0 - decay)
        tendency = p_changed * tendency_changed
        if self.has_gate_head:
            tendency = self.gate(combined) * tendency
        return tendency, None, None, class_logits

    def gate(self, combined):
        """The soft gate, in the form that is trained. After `fold_gate_head_()` tau is 0 and the
        width is 1, so this is a bare sigmoid of the unit and the two parameters are gone."""
        g = self.gate_head(combined).squeeze(-1)
        width = self.gate_width_floor + F.softplus(self.gate_width_param)
        return torch.sigmoid((g - self.gate_tau) / width)

    @torch.no_grad()
    def fold_gate_head_(self):
        """Absorb tau and the width into the gate unit, in place. Called once before export; after
        it, `gate` is sigmoid(gate_head(.)) and nothing outside the unit's weights is needed."""
        if not self.has_gate_head:
            return self
        width = float(self.gate_width_floor + F.softplus(self.gate_width_param))
        tau = float(self.gate_tau)
        self.gate_head.weight.div_(width)
        self.gate_head.bias.sub_(tau).div_(width)
        self.gate_tau.zero_()
        # softplus(x) = 1 - gate_width_floor  =>  x = log(expm1(1 - floor))
        self.gate_width_param.fill_(math.log(math.expm1(1.0 - self.gate_width_floor)))
        return self


BAND_SPECS = {
    ("north", "low"): dict(model_type="changegate", sic_band_lo=0.0, sic_band_hi=0.1),
    ("north", "mid"): dict(model_type="relaxationmoe", sic_band_lo=0.1, sic_band_hi=0.9),
    ("north", "high"): dict(model_type="relaxationmoe", sic_band_lo=0.9, sic_band_hi=1.0),
    ("south", "low"): dict(model_type="changegate", sic_band_lo=0.0, sic_band_hi=0.1),
    ("south", "mid"): dict(model_type="relaxationmoe", sic_band_lo=0.1, sic_band_hi=0.9),
}


# ---------------------------------------------------------------------------
# Plain (no monotonicity penalty) batch loss / epoch / predictions -- for a controlled A/B
# comparison between two feature sets (e.g. rls vs rld) under identical everything else.
#
# model_type-aware: verified against Modeltry22/23's actual training code (not assumed) that
# ChangeGateClassifier (low band) uses GENUINELY DIFFERENT classification-target semantics and
# SIC-weighting from RelaxationMoEClassifier (mid/high band) -- treating them identically was a
# real bug caught when a from-scratch low-band retrain collapsed to CORR~0.19 instead of the
# expected ~0.7 (a real production low-band checkpoint loaded fine, isolating the bug to training,
# not the model/dataset code). Specifically:
#   - RelaxationMoEClassifier: class target is SIGN of the true tendency (inc=0/dec=1), only
#     samples with |true tendency| >= binary_exclude_tau participate in the classification loss.
#     sic_weight = floor + scale*sic*(1-sic) for mid; floor + scale*(1-sic)/(1-0.9) for high
#     (asymmetric taper toward the high-SIC boundary).
#   - ChangeGateClassifier: class target is MAGNITUDE-threshold (unchanged=0/changed=1 by whether
#     |true tendency| >= binary_exclude_tau), ALL valid samples participate (no exclusion) --
#     this is a fundamentally different classification problem, not a relabeling of the same one.
#     sic_weight = floor + scale*sic/0.1 (asymmetric taper toward the shared 0.1 mid-band boundary).
# ---------------------------------------------------------------------------
def batch_loss_plain(model, x, y_target, ocean_frac, sic_raw, tos_raw, sic_hist0, x_future, x_future_raw,
                      base_target_stats=(0.0, 1.0), model_type="relaxationmoe",
                      sic_weight_scale=10.0, sic_weight_floor=1.0,
                      rollout_weight_decay=0.5, binary_exclude_tau=0.02, lambda_class=0.1):
    valid = ocean_frac > 0
    if valid.sum() == 0:
        zero = x.sum() * 0.0
        return zero, zero.detach(), zero.detach(), valid, None, None

    mean, std = base_target_stats
    K = x_future.shape[1]

    if model_type == "changegate":
        def sic_weight_of(sic):
            return sic_weight_floor + sic_weight_scale * sic / 0.1
    elif model_type == "relaxationmoe_high":
        def sic_weight_of(sic):
            return sic_weight_floor + sic_weight_scale * (1.0 - sic) / (1.0 - 0.9)
    else:
        def sic_weight_of(sic):
            return sic_weight_floor + sic_weight_scale * sic * (1.0 - sic)

    pred_0, _, _, class_logits_0 = model(x, sic_raw, tos_raw, sic_hist0)
    true_0 = y_target * std + mean
    w0 = sic_weight_of(sic_raw)
    loss_0 = torch.mean(w0[valid] * (pred_0[valid] - true_0[valid]) ** 2)

    if model_type == "changegate":
        # unchanged(0)/changed(1) by magnitude -- ALL valid samples participate
        class_valid = valid
        class_labels = (true_0.abs() >= binary_exclude_tau).long()
    else:
        # inc(0)/dec(1) by sign -- only samples with non-trivial true tendency participate
        class_valid = valid & (true_0.abs() >= binary_exclude_tau)
        class_labels = (true_0 < 0).long()

    if class_valid.sum() > 0:
        class_loss = F.cross_entropy(class_logits_0[class_valid], class_labels[class_valid])
    else:
        class_loss = x.sum() * 0.0

    total_loss = loss_0
    total_w = 1.0
    sic_hist_cur = torch.cat([sic_hist0[:, 1:], sic_raw.unsqueeze(-1)], dim=-1)
    for j in range(K - 1):
        x_j = x_future[:, j, :]
        sic_j = x_future_raw[:, j, 0]
        tos_j = x_future_raw[:, j, 1]
        sic_next_true_j = x_future_raw[:, j + 1, 0]
        pred_j, _, _, _ = model(x_j, sic_j, tos_j, sic_hist_cur)
        true_j = sic_next_true_j - sic_j
        w_j = sic_weight_of(sic_j)
        rw = rollout_weight_decay ** (j + 1)
        loss_j = torch.mean(w_j[valid] * (pred_j[valid] - true_j[valid]) ** 2)
        total_loss = total_loss + rw * loss_j
        total_w += rw
        sic_hist_cur = torch.cat([sic_hist_cur[:, 1:], sic_j.unsqueeze(-1)], dim=-1)

    reg_loss_final = total_loss / total_w
    loss = reg_loss_final + lambda_class * class_loss

    return loss, reg_loss_final.detach(), class_loss.detach(), valid.detach(), pred_0.detach(), true_0.detach()


def run_epoch(model, loader, optimizer, device, base_target_stats, model_type="relaxationmoe",
              sic_weight_scale=10.0, sic_weight_floor=1.0, rollout_weight_decay=0.5,
              binary_exclude_tau=0.02, lambda_class=0.1):
    """model_type in {"relaxationmoe", "relaxationmoe_high", "changegate"} -- selects the matching
    classification-target semantics and SIC-weighting formula, see batch_loss_plain's docstring."""
    train_mode = optimizer is not None
    model.train(mode=train_mode)
    total_loss = 0.0
    total_valid = 0
    for batch in loader:
        x, y_target, ocean_frac, sic_raw, tos_raw, sic_hist0, x_future, x_future_raw = batch
        x = x.to(device=device, dtype=torch.float32)
        y_target = y_target.to(device=device, dtype=torch.float32)
        ocean_frac = ocean_frac.to(device=device, dtype=torch.float32)
        sic_raw = sic_raw.to(device=device, dtype=torch.float32)
        tos_raw = tos_raw.to(device=device, dtype=torch.float32)
        sic_hist0 = sic_hist0.to(device=device, dtype=torch.float32)
        x_future = x_future.to(device=device, dtype=torch.float32)
        x_future_raw = x_future_raw.to(device=device, dtype=torch.float32)

        if train_mode:
            optimizer.zero_grad(set_to_none=True)
        loss, reg_loss, class_loss, valid, pred_0, true_0 = batch_loss_plain(
            model, x, y_target, ocean_frac, sic_raw, tos_raw, sic_hist0, x_future, x_future_raw,
            base_target_stats=base_target_stats, model_type=model_type,
            sic_weight_scale=sic_weight_scale, sic_weight_floor=sic_weight_floor,
            rollout_weight_decay=rollout_weight_decay, binary_exclude_tau=binary_exclude_tau, lambda_class=lambda_class,
        )
        if train_mode:
            loss.backward()
            optimizer.step()
        n_valid = int(valid.sum().item())
        if n_valid == 0:
            continue
        total_loss += loss.item() * n_valid
        total_valid += n_valid
    return total_loss / max(total_valid, 1)


@torch.no_grad()
def collect_predictions(model, loader, device, base_target_stats):
    model.eval()
    mean, std = base_target_stats
    preds, trues = [], []
    for batch in loader:
        x, y_target, ocean_frac, sic_raw, tos_raw, sic_hist0, x_future, x_future_raw = batch
        x = x.to(device=device, dtype=torch.float32)
        sic_raw = sic_raw.to(device=device, dtype=torch.float32)
        tos_raw = tos_raw.to(device=device, dtype=torch.float32)
        sic_hist0 = sic_hist0.to(device=device, dtype=torch.float32)
        ocean_frac = ocean_frac.to(device=device, dtype=torch.float32)
        pred_raw, _, _, _ = model(x, sic_raw, tos_raw, sic_hist0)
        true_raw = y_target.to(device=device, dtype=torch.float32) * std + mean
        valid = ocean_frac > 0
        preds.append(pred_raw[valid].cpu().numpy())
        trues.append(true_raw[valid].cpu().numpy())
    return np.concatenate(preds), np.concatenate(trues)


def write_curvature_declaration(out_dir, cross_columns, curvature_tanh_scale=None,
                                curvature_laplacian=None):
    """Declare, alongside an exported weight package, the cross-feature curvature column it was
    TRAINED on.

    MLSeaIceV4.initialize! reads this file and refuses to run when the model's own
    curvature_tanh_scale / curvature_laplacian disagree with it. Call this from every export script
    right after writing a band's weights. The column's definition used to live only in the Julia run
    scripts' flag lists, which drifted away from the weights three times (2026-09-29, 2026-10-15,
    2026-10-27); the 2026-10-27 case silently fed the network a different operator for every coupled
    run of that package and invalidated three 3-year runs.

    cross_columns < 3 means the package has no curvature column, and the two settings are omitted.
    The regression test ml_seaice_v4_curvature_declaration.jl asserts EVERY shipped package has this
    file, so a new export that forgets the call fails the test suite rather than failing silently.
    """
    from pathlib import Path

    lines = [
        "# Declares the cross-feature curvature column these weights were TRAINED on.",
        "# MLSeaIceV4.initialize! validates its own settings against this file and errors on a",
        "# mismatch, so the column's definition can no longer drift away from the weights that",
        "# were fitted to it. Written by sic_pipeline_lib.write_curvature_declaration.",
        f"cross_columns={int(cross_columns)}",
    ]
    if int(cross_columns) >= 3:
        if curvature_tanh_scale is None or curvature_laplacian is None:
            raise ValueError("a 3-column package must declare curvature_tanh_scale and "
                             "curvature_laplacian")
        lines += [f"curvature_tanh_scale={float(curvature_tanh_scale)}",
                  f"curvature_laplacian={str(bool(curvature_laplacian)).lower()}"]
    (Path(out_dir) / "curvature.txt").write_text("\n".join(lines) + "\n")
