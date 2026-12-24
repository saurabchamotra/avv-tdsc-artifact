"""
AVF diagnostic indicators — Section IV-B and Algorithm 1, lines 7-10.

    D_A1 <- {A1_H, A1_PRS, A1_CBM}          from port distributions and bursts
    D_A2 <- {A2_Jacc, A2_JS}                 from adjacent per-IP windows
    D_A3 <- {A3_Var, A3_CP, A3_Cos}          from drift, change-points, PSSE continuity
    D    <- sanitize(D_A1 u D_A2 u D_A3)

All indicators are computed per (day, remote_ip) observation and are
strictly diagnostic: they are never used as clustering features
directly (they are consumed only by the AVF-HF regulation stage in
src/avf_hf/regulation.py), and are computed independently of actor
labels, cluster assignments, or any downstream clustering-quality
metric (Sec. IV-C).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import entropy as _entropy


def _shannon_entropy(counts: np.ndarray) -> float:
    counts = np.asarray(counts, dtype=float)
    if counts.sum() <= 0:
        return 0.0
    p = counts / counts.sum()
    return float(_entropy(p, base=np.e))


def _jsd(p: np.ndarray, q: np.ndarray) -> float:
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    if p.sum() <= 0 or q.sum() <= 0:
        return 0.0
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)
    eps = 1e-12
    kl_pm = np.sum(p * np.log((p + eps) / (m + eps)))
    kl_qm = np.sum(q * np.log((q + eps) / (m + eps)))
    return float(0.5 * kl_pm + 0.5 * kl_qm)


def compute_a1(feat_base: pd.DataFrame, df: pd.DataFrame, port_cols: list[str]) -> pd.DataFrame:
    """A1: port entropy (H), port-range spread (PRS), campaign burst marker (CBM)."""
    bow = feat_base[port_cols].values
    H = np.array([_shannon_entropy(row) for row in bow])

    # Port-range spread: normalized span between min/max targeted port
    # per window, plus distinct-port breadth. Computed directly from df
    # so it is not restricted to the top-K BOW block.
    span = (
        df.groupby(["day", "remote_ip"])["local_port"]
        .agg(lambda s: (s.max() - s.min()) / 65535.0)
    )
    span = span.reindex(feat_base.index).fillna(0.0)
    PRS = span.values

    # Campaign burst marker: ratio of the busiest hour of the window to
    # the window's mean hourly rate (1.0 = perfectly uniform activity;
    # high values indicate a synchronized probing burst).
    hourly = df.copy()
    hourly["hour"] = hourly["attack_time"].dt.floor("h")
    burst = (
        hourly.groupby(["day", "remote_ip", "hour"]).size()
        .groupby(level=[0, 1])
        .agg(lambda x: x.max() / (x.mean() + 1e-9))
    )
    burst = burst.reindex(feat_base.index).fillna(1.0)
    CBM = burst.values

    return pd.DataFrame({"A1_H": H, "A1_PRS": PRS, "A1_CBM": CBM}, index=feat_base.index)


def compute_a2_a3(feat_base: pd.DataFrame, port_cols: list[str],
                   psse: dict, cp_z_threshold: float = 2.0) -> pd.DataFrame:
    """
    A2: adjacent-window Jaccard stability (A2_Jacc) and Jensen-Shannon
    divergence (A2_JS). A3: drift variance (A3_Var), change-point count
    (A3_CP), and PSSE cosine continuity (A3_Cos). Computed per IP over
    its chronologically ordered active windows.
    """
    bow = feat_base[port_cols]
    out = pd.DataFrame(
        index=feat_base.index,
        data={
            "A2_Jacc": 1.0, "A2_JS": 0.0,
            "A3_Var": 0.0, "A3_CP": 0, "A3_Cos": 1.0,
        },
    )

    for ip, idx in feat_base.groupby(level="remote_ip").groups.items():
        rows = sorted(idx, key=lambda k: k[0])  # chronological by day
        if len(rows) < 2:
            continue

        jaccs, jsds, coss = [], [], []
        for prev, cur in zip(rows[:-1], rows[1:]):
            v_prev = bow.loc[prev].values
            v_cur = bow.loc[cur].values

            set_prev = set(np.nonzero(v_prev)[0])
            set_cur = set(np.nonzero(v_cur)[0])
            union = set_prev | set_cur
            jacc = len(set_prev & set_cur) / len(union) if union else 1.0
            jaccs.append(jacc)

            jsd = _jsd(v_prev, v_cur)
            jsds.append(jsd)

            e_prev, e_cur = psse.get(prev), psse.get(cur)
            if e_prev is not None and e_cur is not None:
                na, nb = np.linalg.norm(e_prev), np.linalg.norm(e_cur)
                cos = float(np.dot(e_prev, e_cur) / (na * nb)) if na > 0 and nb > 0 else 1.0
            else:
                cos = 1.0
            coss.append(cos)

            out.loc[cur, "A2_Jacc"] = jacc
            out.loc[cur, "A2_JS"] = jsd
            out.loc[cur, "A3_Cos"] = cos

        # Drift variance: variance of the JSD sequence up to and
        # including each window (a running instability measure).
        jsd_arr = np.array(jsds)
        if len(jsd_arr) > 0:
            mu = jsd_arr.mean()
            sd = jsd_arr.std() + 1e-9
            z = (jsd_arr - mu) / sd
            cps = np.abs(z) > cp_z_threshold
            running_var = pd.Series(jsd_arr).expanding().var().fillna(0.0).values
            running_cp = pd.Series(cps.astype(int)).expanding().sum().fillna(0).values
            for k, cur in enumerate(rows[1:]):
                out.loc[cur, "A3_Var"] = running_var[k]
                out.loc[cur, "A3_CP"] = running_cp[k]

    return out


def compute_indicators(feat_base: pd.DataFrame, df: pd.DataFrame,
                        port_cols: list[str], psse: dict) -> pd.DataFrame:
    """D <- sanitize(D_A1 u D_A2 u D_A3) -- Algorithm 1, line 10."""
    d_a1 = compute_a1(feat_base, df, port_cols)
    d_a23 = compute_a2_a3(feat_base, port_cols, psse)
    D = d_a1.join(d_a23)
    D = D.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return D
