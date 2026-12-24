"""
Vectorised equivalent of DailyFeatureFactory.build_daily (scripts/fixed_backbone_reference.py).

The reference computes the adjacent-window indicators (JSD, Jaccard instability, cosine drift,
gap days, rolling drift variance) in a Python loop over IPs and IP-days with scalar `.iloc`
writes. On Dataset II (about 700k IP-days) that loop dominates the run time. This module computes
the same quantities with array operations:

  * identical inputs: the reference's own counts / probs / base aggregation code is reused unchanged;
  * identical formulas: JSD, Jaccard, cosine drift and gap exactly as in the reference, applied row-wise
    to (previous window, current window) pairs within each IP, ordered by date;
  * identical rolling variance: pandas rolling(window=3, min_periods=2).var() over each IP's drift
    sequence with a leading 0.0 for the first window, as in the reference.

The only possible difference is floating-point summation order (the reference uses np.dot and
np.linalg.norm on one row at a time). `equivalence_report` measures the difference against the
reference on any data set; the evaluation script runs it on Dataset I before using this module.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-12


def build_daily_fast(factory, data: pd.DataFrame):
    if not factory.top_ports_:
        raise RuntimeError("The top-port vocabulary has not been initialized.")

    # ---- unchanged from the reference -------------------------------------------------
    work = data[["timestamp", "date", "src_ip", "dst_port"]].copy()
    top_set = set(factory.top_ports_)
    work["port_token"] = np.where(
        work["dst_port"].isin(top_set),
        "p_" + work["dst_port"].astype(str),
        "p_OTHER",
    )
    counts = (
        work.groupby(["date", "src_ip", "port_token"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=factory.port_columns_, fill_value=0)
        .sort_index()
    )
    row_sum = counts.sum(axis=1).replace(0, 1)
    probs = counts.div(row_sum, axis=0).astype(np.float32)

    grouped = work.groupby(["date", "src_ip"])
    base = grouped.agg(
        req_count=("dst_port", "size"),
        uniq_ports=("dst_port", "nunique"),
        min_port=("dst_port", "min"),
        max_port=("dst_port", "max"),
    ).reindex(counts.index)

    work["hour"] = work["timestamp"].dt.hour
    hourly = work.groupby(["date", "src_ip", "hour"]).size().rename("n")
    hstats = hourly.groupby(level=[0, 1]).agg(["mean", "std", "max"]).fillna(0.0)
    burst_cv = hstats["std"] / hstats["mean"].replace(0, np.nan)
    burst_peak = hstats["max"] / hstats["mean"].replace(0, np.nan)

    P = probs.values
    base["entropy"] = -(P.astype(float) * np.log(P.astype(float) + EPS)).sum(axis=1) / max(
        np.log(P.shape[1] + EPS), 1.0)
    base["top_concentration"] = P.max(axis=1)
    base["port_range_spread"] = (base["max_port"] - base["min_port"]).clip(lower=0) / 65535.0
    base["burst_cv"] = burst_cv.reindex(base.index).fillna(0.0).clip(0, 20)
    base["burst_peak"] = burst_peak.reindex(base.index).fillna(0.0).clip(0, 50)
    base["log_req_count"] = np.log1p(base["req_count"])
    base["log_uniq_ports"] = np.log1p(base["uniq_ports"])

    # ---- adjacent-window indicators, vectorised ----------------------------------------
    n = len(base)
    dates = base.index.get_level_values("date").to_numpy()
    ips = base.index.get_level_values("src_ip").to_numpy()
    ip_codes = pd.factorize(ips)[0]
    order = np.lexsort((dates, ip_codes))            # by IP, then date (dates unique within an IP)
    oc = ip_codes[order]
    has_prev = np.r_[False, oc[1:] == oc[:-1]]
    cur = order[has_prev]
    prev = order[np.flatnonzero(has_prev) - 1]

    p, q = P[prev], P[cur]                           # float32, as in the reference
    p = p / (p.sum(axis=1, keepdims=True) + EPS)
    q = q / (q.sum(axis=1, keepdims=True) + EPS)
    m = 0.5 * (p + q)
    jsd = (0.5 * np.sum(p * np.log((p + EPS) / (m + EPS)), axis=1)
           + 0.5 * np.sum(q * np.log((q + EPS) / (m + EPS)), axis=1)).astype(float)
    pp, qq = P[prev], P[cur]
    supp_p, supp_q = pp > 0, qq > 0
    union = np.logical_or(supp_p, supp_q).sum(axis=1)
    jac = np.logical_and(supp_p, supp_q).sum(axis=1) / np.maximum(union, 1)
    # Cosine drift: the reference's exact per-row expression (BLAS dot / norm on one float32 row
    # at a time); a vectorised sum would change the summation order in the last bits.
    drift = np.fromiter(
        (float(np.clip(1.0 - float(np.dot(P[a], P[b]) / (np.linalg.norm(P[a]) * np.linalg.norm(P[b]) + EPS)),
                       0.0, 2.0)) for a, b in zip(prev, cur)),
        dtype=float, count=len(cur))
    gap = np.maximum((pd.to_datetime(dates[cur]) - pd.to_datetime(dates[prev])).days.to_numpy(), 0)

    out = {k: np.zeros(n) for k in ("jsd", "jaccard_instability", "cosine_drift", "gap_days", "drift_variance")}
    out["jsd"][cur] = jsd
    out["jaccard_instability"][cur] = 1.0 - jac
    out["cosine_drift"][cur] = drift
    out["gap_days"][cur] = gap
    drift_seq = np.zeros(n)
    drift_seq[cur] = drift                            # first window of each IP keeps 0.0, as in the reference
    s = pd.Series(drift_seq[order])
    rv = s.groupby(oc).rolling(window=3, min_periods=2).var().reset_index(level=0, drop=True)
    out["drift_variance"][order] = rv.sort_index().fillna(0.0).to_numpy()
    for k, v in out.items():
        base[k] = v

    base = base.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return base, probs


def equivalence_report(factory, data: pd.DataFrame) -> dict:
    """Run the reference and the fast version on the same data and compare every column."""
    ref_b, ref_p = factory.build_daily(data)
    fb, fp = build_daily_fast(factory, data)
    fb = fb[ref_b.columns]
    diff = (fb - ref_b).abs().max()
    return dict(
        rows=int(len(ref_b)),
        index_identical=bool(fb.index.equals(ref_b.index)),
        probs_identical=bool(fp.equals(ref_p)),
        max_abs_diff_by_column={c: float(v) for c, v in diff.items()},
        max_abs_diff=float(diff.max()),
        exactly_equal_columns=[c for c in ref_b.columns if np.array_equal(fb[c].to_numpy(), ref_b[c].to_numpy())],
    )
