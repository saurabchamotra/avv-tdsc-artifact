"""
Data loading and schema normalization for the AVF / AVF-HF artifact.

Expected raw schema (Dataset I / Dataset II telescope exports and the
sanitized sample released with this repository):

    local_ip       -- monitored (destination) telescope host identifier
    remote_ip      -- source IP address of the unsolicited connection
    local_port     -- destination port targeted on the telescope host
    attack_time    -- full timestamp of the connection attempt
    Threat_Actor   -- GreyNoise-enriched weak label (may be absent/NaN)
    date           -- calendar date of the connection (redundant with
                       attack_time, kept for convenience/back-compat)

All functions in this module are label-independent except where the
Threat_Actor column is explicitly requested (e.g. for eligibility
cohort construction and post-hoc external evaluation, per Sec. III-A
of the paper: labels are never used as clustering/regulation inputs).
"""
from __future__ import annotations

import pandas as pd

REQUIRED_COLUMNS = ["local_ip", "remote_ip", "local_port", "attack_time"]


def load_telescope_csv(path: str) -> pd.DataFrame:
    """Load a raw or sanitized telescope export and normalize dtypes."""
    df = pd.read_csv(path)

    # Drop stray pandas index columns that sometimes leak into exports.
    drop_cols = [c for c in df.columns if c.lower().startswith("unnamed")]
    if drop_cols:
        df = df.drop(columns=drop_cols)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {missing}")

    df["attack_time"] = pd.to_datetime(df["attack_time"], errors="coerce")
    df = df.dropna(subset=["attack_time", "remote_ip", "local_port"]).copy()
    df["local_port"] = df["local_port"].astype(int)
    df["day"] = df["attack_time"].dt.floor("D")

    if "Threat_Actor" not in df.columns:
        df["Threat_Actor"] = pd.NA

    return df.reset_index(drop=True)


def chronological_split(
    df: pd.DataFrame,
    calibration_end: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split into (development/calibration partition, locked evaluation
    partition) at a fixed calendar boundary, per the non-circular
    evaluation protocol of Sec. VII-A. `calibration_end` is inclusive.
    """
    boundary = pd.Timestamp(calibration_end)
    calib = df[df["day"] <= boundary].copy()
    locked = df[df["day"] > boundary].copy()
    return calib, locked


def apply_minimum_support_filter(
    df: pd.DataFrame,
    min_records_per_ip: int = 5,
    min_records_per_actor: int = 100,
) -> pd.DataFrame:
    """
    Reproduces the eligibility filtering described in Sec. V-A / VII-A:
    drop source IPs with too few retained connection records, then drop
    enriched actor classes with too few records after IP-level filtering.
    Criteria are fixed and applied without reference to clustering
    outcomes, Silhouette, Purity, AMI, ARI, or DBI.
    """
    ip_counts = df.groupby("remote_ip").size()
    keep_ips = ip_counts[ip_counts >= min_records_per_ip].index
    out = df[df["remote_ip"].isin(keep_ips)].copy()

    if out["Threat_Actor"].notna().any():
        actor_counts = out.groupby("Threat_Actor").size()
        keep_actors = actor_counts[actor_counts >= min_records_per_actor].index
        out = out[out["Threat_Actor"].isin(keep_actors)].copy()

    return out.reset_index(drop=True)
