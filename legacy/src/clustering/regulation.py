"""
AVF-HF regulation strategies — Table VIII, Sec. VI-A/B, Algorithm 1
lines 11-12:

    R        <- AVFRegime(D, Gamma)
    feat_reg <- Regulate(feat_base, R)     # gate, smooth, or segment

  A1 violation (co-occurrence / dispersion) -> dispersion suppression,
      port reweighting: suppress the long tail of the per-window
      Bag-of-Ports vector so representation mass concentrates on the
      dominant, discriminative ports rather than incidental overlap.
  A2 violation (per-IP stability)          -> temporal smoothing / noise
      damping: causal EWMA of the base features across an IP's
      chronologically ordered windows, limiting noise propagation
      across embedding updates.
  A3 violation (smooth evolution)          -> regime segmentation:
      abrupt diagnosed regime shifts reset the EWMA smoothing state
      rather than being smoothed across, so representations are
      re-initialized at detected regime boundaries instead of being
      forced to evolve incrementally through them.

These strategies operate on behavioral mechanisms, not actor
identities: the same rule applies regardless of which actor produced
a given (day, remote_ip) observation (Sec. VI-B).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.assumptions.thresholds import Thresholds, flag_violations


def avf_regime(D: pd.DataFrame, gamma: Thresholds) -> pd.DataFrame:
    """R <- AVFRegime(D, Gamma) -- Algorithm 1, line 11."""
    return flag_violations(D, gamma)


def _dispersion_suppress(row: np.ndarray, keep_frac: float = 0.35) -> np.ndarray:
    """Zero out the low-mass tail of a port-count row and renormalize,
    concentrating representation mass on the dominant ports."""
    if row.sum() <= 0:
        return row
    thresh = keep_frac * row.max()
    suppressed = np.where(row >= thresh, row, 0.0)
    if suppressed.sum() <= 0:
        return row
    return suppressed * (row.sum() / suppressed.sum())


def regulate(feat_base: pd.DataFrame, port_cols: list[str],
             R: pd.DataFrame, ewma_alpha: float = 0.4) -> pd.DataFrame:
    """feat_reg <- Regulate(feat_base, R) -- Algorithm 1, line 12."""
    feat_reg = feat_base.copy()
    feat_reg[["req", "uniq"] + port_cols] = feat_reg[["req", "uniq"] + port_cols].astype(float)

    # --- A1: dispersion suppression / port reweighting ---
    a1_idx = R.index[R["A1_gate"]]
    for key in a1_idx:
        feat_reg.loc[key, port_cols] = _dispersion_suppress(
            feat_reg.loc[key, port_cols].values.astype(float)
        )

    # --- A2 continuity smoothing + A3 regime segmentation ---
    numeric_cols = ["req", "uniq"] + port_cols
    for ip, idx in feat_base.groupby(level="remote_ip").groups.items():
        rows = sorted(idx, key=lambda k: k[0])
        if len(rows) < 2:
            continue

        state = feat_reg.loc[rows[0], numeric_cols].values.astype(float)
        for key in rows[1:]:
            regime_break = bool(R.loc[key, "A3_violated"])
            if regime_break:
                # Regime segmentation: reset smoothing state at the
                # diagnosed abrupt shift rather than smoothing across it.
                state = feat_reg.loc[key, numeric_cols].values.astype(float)
                continue

            if bool(R.loc[key, "A2_violated"]):
                cur = feat_reg.loc[key, numeric_cols].values.astype(float)
                smoothed = ewma_alpha * cur + (1 - ewma_alpha) * state
                feat_reg.loc[key, numeric_cols] = smoothed
                state = smoothed
            else:
                state = feat_reg.loc[key, numeric_cols].values.astype(float)

    return feat_reg
