"""
AVF diagnostic thresholds — Table VI and Sec. IV-C.

Thresholds are calibrated ONCE on the calibration partition of
Dataset I using pooled empirical distributions of the A1-A3 indicators.
Calibration is actor-agnostic: no actor identities, cluster
assignments, Silhouette, Purity, AMI, ARI, or DBI are used. After
calibration, thresholds are frozen and reused unchanged for the
locked-holdout, cross-cohort, preprocessing-control, and
factorial-ablation experiments (Sec. VII-A).

    A1 violated: H > 3.5 together with broad PRS
    A2 violated: JSD > tau_A2 = 0.3
    A3 violated: drift/change-point statistic > Dataset I 90th percentile

    AVF-HF gating (Sec. IV-C, VI-A): the stricter A1 condition H > 4.0
    is a regulation-activation threshold, distinct from the A1
    diagnostic threshold above; both are calibrated on Dataset I and
    held fixed thereafter.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Thresholds:
    a1_entropy: float          # A1 diagnostic threshold (Table VI)
    a1_entropy_gate: float     # A1 AVF-HF regulation-activation threshold (Sec. IV-C)
    a1_prs_broad: float        # "broad PRS" co-condition, calibration median
    a2_jsd: float = 0.3        # tau_A2, fixed per paper (Sec. IV-C)
    a3_percentile: float = 90.0
    a3_stat: float = 0.0       # resolved at calibration time


def calibrate_thresholds(D_calib: pd.DataFrame) -> Thresholds:
    """Estimate and freeze Gamma from the calibration-partition diagnostics."""
    a1_entropy = 3.5
    a1_entropy_gate = 4.0
    a1_prs_broad = float(np.median(D_calib["A1_PRS"])) if len(D_calib) else 0.0
    a3_stat = float(np.percentile(D_calib["A3_Var"], 90.0)) if len(D_calib) else 0.0

    return Thresholds(
        a1_entropy=a1_entropy,
        a1_entropy_gate=a1_entropy_gate,
        a1_prs_broad=a1_prs_broad,
        a3_stat=a3_stat,
    )


def flag_violations(D: pd.DataFrame, gamma: Thresholds) -> pd.DataFrame:
    """Return boolean violation flags (diagnostic, Table VI) and the
    stricter AVF-HF gating flag (Sec. IV-C) for every (day, remote_ip) row."""
    out = pd.DataFrame(index=D.index)
    out["A1_violated"] = (D["A1_H"] > gamma.a1_entropy) & (D["A1_PRS"] >= gamma.a1_prs_broad)
    out["A1_gate"] = D["A1_H"] > gamma.a1_entropy_gate
    out["A2_violated"] = D["A2_JS"] > gamma.a2_jsd
    out["A3_violated"] = D["A3_Var"] > gamma.a3_stat
    return out
