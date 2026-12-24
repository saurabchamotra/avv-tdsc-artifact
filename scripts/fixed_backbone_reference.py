from __future__ import annotations
"""
Fixed-backbone AVF / AVF-HF reference implementation (manuscript Tables XV-XVIII).

GENERATED FILE - do not edit by hand. Produced by extract_reference.py, which copies
these definitions verbatim from code cells 0-8 of:

    AVFHF_Experiment1_Corrected_Baseline_Controls.ipynb
    sha256 = f61de750c38905b4b0b316d3c7481b8be9b90f22f2874f30ed8c9ee50ddea6f9

Only the notebook's top-level statements that execute the pipeline were dropped.
The benchmark sets the module globals those functions read: factory,
A3_SCORE_THRESHOLD and label_audit (and, for validation only, the globals
read by make_variant_representation / make_backbone_control_representation).
"""


# --- from notebook code cell 0
import json


# --- from notebook code cell 0
import math


# --- from notebook code cell 0
import os


# --- from notebook code cell 0
import platform


# --- from notebook code cell 0
import random


# --- from notebook code cell 0
import sys


# --- from notebook code cell 0
import warnings


# --- from notebook code cell 0
from dataclasses import dataclass, asdict


# --- from notebook code cell 0
from itertools import product


# --- from notebook code cell 0
from pathlib import Path


# --- from notebook code cell 0
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple


# --- from notebook code cell 0
import numpy as np


# --- from notebook code cell 0
import pandas as pd


# --- from notebook code cell 0
import matplotlib.pyplot as plt


# --- from notebook code cell 0
from scipy.stats import wilcoxon


# --- from notebook code cell 0
from sklearn.cluster import KMeans


# --- from notebook code cell 0
from sklearn.decomposition import PCA, TruncatedSVD


# --- from notebook code cell 0
from sklearn.feature_extraction.text import TfidfTransformer


# --- from notebook code cell 0
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_samples,
    silhouette_score,
)


# --- from notebook code cell 0
from sklearn.preprocessing import StandardScaler, normalize


# --- from notebook code cell 0
try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_AVAILABLE = True
except Exception:
    TORCH_AVAILABLE = False


warnings.filterwarnings("ignore")


# --- from notebook code cell 0
@dataclass(frozen=True)
class Config:
    # Update this list when running locally.
    csv_candidates: Tuple[str, ...] = (
        "sample_data_asiaccs.csv",
        "/mnt/data/sample_data_asiaccs.csv",
        #"C:\saurabh\devlopment\Threat_actor\Test_Data_dependable_secure_2.csv",
        r"C:\saurabh\devlopment\Threat_actor\darkvec-idarkvec\sample_data_asiaccs.csv",
    )
    output_dir: str = "baseline_preprocessing_controls_outputs"

    # Same chronological cohort protocol as Experiment 2
    calibration_fraction: float = 0.60
    min_connections_per_ip: int = 5
    min_active_days_eval: int = 2
    label_min_dominance: float = 0.80

    # Shared representation backbone
    top_ports: int = 256
    port_latent_dim: int = 32
    encoder_kind: str = "autoencoder"  # or explicitly "pca"
    encoder_hidden_dim: int = 96
    encoder_latent_dim: int = 32
    encoder_epochs: int = 50
    encoder_batch_size: int = 512
    encoder_lr: float = 1e-3

    # Classical preprocessing controls; fixed before holdout evaluation
    h1_entropy_quantile: float = 0.90
    h3_jsd_quantile: float = 0.90
    h2_ewma_alpha: float = 0.30

    # AVF-HF regulation settings, kept identical to corrected Experiment 2
    a1_sharpen_strength: float = 1.50
    a2_smoothing_strength: float = 0.70
    a2_min_alpha: float = 0.25
    a3_aggregate_quantile: float = 0.90
    a3_persistence_windows: int = 2
    a3_min_recent_windows: int = 2

    # Simple baseline representation
    simple_svd_dim: int = 32

    # Clustering
    k_min: int = 2
    k_max: int = 12
    silhouette_sample_size: int = 5000
    k_selection_n_init: int = 10
    final_kmeans_n_init: int = 20

    # Repeated runs
    seeds: Tuple[int, ...] = (11, 17, 23, 29, 31)


# --- from notebook code cell 0
CFG = Config()


# --- from notebook code cell 0
HIGHER_IS_BETTER = {
    "Silhouette": True,
    "AMI": True,
    "ARI": True,
    "Purity": True,
    "Calinski_Harabasz": True,
    "Fragmentation": False,
    "Davies_Bouldin": False,
    "Negative_Silhouette_Ratio": False,
}


# --- from notebook code cell 1
COLUMN_ALIASES = {
    "remote_ip": "src_ip",
    "source_ip": "src_ip",
    "local_port": "dst_port",
    "destination_port": "dst_port",
    "attack_time": "timestamp",
    "time": "timestamp",
    "actor": "Threat_Actor",
    "threat_actor": "Threat_Actor",
}


# --- from notebook code cell 1
def resolve_csv_path(candidates: Sequence[str]) -> Path:
    for candidate in candidates:
        p = Path(candidate)
        if p.exists():
            return p
    raise FileNotFoundError(
        "Dataset not found. Set CFG.csv_candidates or place "
        "'sample_data_asiaccs.csv' beside the notebook."
    )


# --- from notebook code cell 1
def load_dataset(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    rename = {c: COLUMN_ALIASES[c] for c in df.columns if c in COLUMN_ALIASES}
    df = df.rename(columns=rename).copy()

    required = {"timestamp", "src_ip", "dst_port"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns after normalization: {sorted(missing)}")

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=False)
    df["dst_port"] = pd.to_numeric(df["dst_port"], errors="coerce")
    df = df.dropna(subset=["timestamp", "src_ip", "dst_port"]).copy()
    df["src_ip"] = df["src_ip"].astype(str)
    df["dst_port"] = df["dst_port"].astype(np.int32)
    df = df[df["dst_port"].between(0, 65535)].copy()
    df["date"] = df["timestamp"].dt.floor("D")

    if "Threat_Actor" not in df.columns:
        df["Threat_Actor"] = "Unknown"
    df["Threat_Actor"] = (
        df["Threat_Actor"]
        .fillna("Unknown")
        .astype(str)
        .str.strip()
        .str.lower()
        .replace({"": "unknown", "nan": "unknown", "none": "unknown"})
    )

    # Unsupervised activity filter: no actor label is consulted.
    counts = df.groupby("src_ip").size()
    eligible_ips = counts[counts >= CFG.min_connections_per_ip].index
    df = df[df["src_ip"].isin(eligible_ips)].sort_values("timestamp").reset_index(drop=True)
    return df


# --- from notebook code cell 1
def build_label_audit(df: pd.DataFrame) -> pd.DataFrame:
    """Create evaluation-only actor labels without exposing labels to the pipeline."""
    known = df[~df["Threat_Actor"].isin({"unknown", "unlabeled", "other"})].copy()
    if known.empty:
        return pd.DataFrame(
            columns=["src_ip", "actor_label", "label_status", "dominance", "n_known_labels"]
        )

    counts = (
        known.groupby(["src_ip", "Threat_Actor"])
        .size()
        .rename("n")
        .reset_index()
    )
    totals = counts.groupby("src_ip")["n"].sum().rename("total")
    ranked = counts.sort_values(["src_ip", "n", "Threat_Actor"], ascending=[True, False, True])
    top = ranked.groupby("src_ip", as_index=False).first()
    top = top.join(totals, on="src_ip")
    top["dominance"] = top["n"] / top["total"].clip(lower=1)
    nlabels = counts.groupby("src_ip")["Threat_Actor"].nunique().rename("n_known_labels")
    top = top.join(nlabels, on="src_ip")
    top["label_status"] = np.where(
        (top["n_known_labels"] == 1) | (top["dominance"] >= CFG.label_min_dominance),
        "eligible",
        "ambiguous",
    )
    return top.rename(columns={"Threat_Actor": "actor_label"})[
        ["src_ip", "actor_label", "label_status", "dominance", "n_known_labels"]
    ]


# --- from notebook code cell 2
def chronological_split(df: pd.DataFrame, fraction: float):
    dates = np.array(sorted(df["date"].dropna().unique()))
    if len(dates) < 6:
        raise ValueError("At least six distinct dates are required for chronological ablation.")
    cut_idx = int(np.clip(math.floor(len(dates) * fraction), 2, len(dates) - 2))
    cutoff = pd.Timestamp(dates[cut_idx])
    calibration = df[df["date"] < cutoff].copy()
    holdout = df[df["date"] >= cutoff].copy()
    return calibration, holdout, cutoff


# --- from notebook code cell 3
EPS = 1e-12
# Tolerance for A3 scores tied with the threshold. 0 is the exact comparison used for Tables X to XVII of the paper;
# the scripts in experiments/revision_r2 set it to 1e-6.
A3_TOLERANCE = 0.0


# --- from notebook code cell 3
def _row_entropy(P: np.ndarray) -> np.ndarray:
    P = np.asarray(P, dtype=float)
    return -(P * np.log(P + EPS)).sum(axis=1) / max(np.log(P.shape[1] + EPS), 1.0)


# --- from notebook code cell 3
def _jsd(p: np.ndarray, q: np.ndarray) -> float:
    p = p / (p.sum() + EPS)
    q = q / (q.sum() + EPS)
    m = 0.5 * (p + q)
    return float(
        0.5 * np.sum(p * np.log((p + EPS) / (m + EPS)))
        + 0.5 * np.sum(q * np.log((q + EPS) / (m + EPS)))
    )


# --- from notebook code cell 3
class DailyFeatureFactory:
    """Fit global representation choices on calibration traffic only."""

    def __init__(self, top_ports: int, latent_dim: int):
        self.top_ports_n = int(top_ports)
        self.latent_dim = int(latent_dim)
        self.top_ports_: List[int] = []
        self.port_columns_: List[str] = []
        self.svd_: TruncatedSVD | None = None
        self.actual_latent_dim_: int = 0

    def fit(self, calibration_df: pd.DataFrame):
        self.top_ports_ = (
            calibration_df["dst_port"].value_counts().head(self.top_ports_n).index.astype(int).tolist()
        )
        self.port_columns_ = [f"p_{p}" for p in self.top_ports_] + ["p_OTHER"]
        daily, probs = self.build_daily(calibration_df)
        max_components = min(self.latent_dim, probs.shape[0] - 1, probs.shape[1] - 1)
        if max_components < 2:
            raise ValueError("Insufficient calibration variation for the port latent basis.")
        self.actual_latent_dim_ = int(max_components)
        self.svd_ = TruncatedSVD(n_components=self.actual_latent_dim_, random_state=0)
        self.svd_.fit(probs.values)
        return self

    def build_daily(self, data: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        if not self.top_ports_:
            raise RuntimeError("The top-port vocabulary has not been initialized.")

        work = data[["timestamp", "date", "src_ip", "dst_port"]].copy()
        top_set = set(self.top_ports_)
        work["port_token"] = np.where(
            work["dst_port"].isin(top_set),
            "p_" + work["dst_port"].astype(str),
            "p_OTHER",
        )

        counts = (
            work.groupby(["date", "src_ip", "port_token"])
            .size()
            .unstack(fill_value=0)
            .reindex(columns=self.port_columns_, fill_value=0)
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
        base["entropy"] = _row_entropy(P)
        base["top_concentration"] = P.max(axis=1)
        base["port_range_spread"] = (
            (base["max_port"] - base["min_port"]).clip(lower=0) / 65535.0
        )
        base["burst_cv"] = burst_cv.reindex(base.index).fillna(0.0).clip(0, 20)
        base["burst_peak"] = burst_peak.reindex(base.index).fillna(0.0).clip(0, 50)
        base["log_req_count"] = np.log1p(base["req_count"])
        base["log_uniq_ports"] = np.log1p(base["uniq_ports"])

        # Adjacent-window metrics, computed independently for every IP.
        base["jsd"] = 0.0
        base["jaccard_instability"] = 0.0
        base["cosine_drift"] = 0.0
        base["gap_days"] = 0.0
        base["drift_variance"] = 0.0

        date_values = base.index.get_level_values("date").to_numpy()
        ip_values = base.index.get_level_values("src_ip").to_numpy()
        col_jsd = base.columns.get_loc("jsd")
        col_jac = base.columns.get_loc("jaccard_instability")
        col_cos = base.columns.get_loc("cosine_drift")
        col_gap = base.columns.get_loc("gap_days")
        col_var = base.columns.get_loc("drift_variance")

        for ip in pd.unique(ip_values):
            positions = np.flatnonzero(ip_values == ip)
            positions = positions[np.argsort(date_values[positions])]
            drifts = []
            for j, pos in enumerate(positions):
                if j == 0:
                    drifts.append(0.0)
                    continue
                prev = positions[j - 1]
                p, q = P[prev], P[pos]
                base.iloc[pos, col_jsd] = _jsd(p, q)
                supp_p, supp_q = p > 0, q > 0
                union = np.logical_or(supp_p, supp_q).sum()
                jac = np.logical_and(supp_p, supp_q).sum() / max(union, 1)
                base.iloc[pos, col_jac] = 1.0 - jac
                cos = float(np.dot(p, q) / (np.linalg.norm(p) * np.linalg.norm(q) + EPS))
                drift = float(np.clip(1.0 - cos, 0.0, 2.0))
                base.iloc[pos, col_cos] = drift
                gap = (pd.Timestamp(date_values[pos]) - pd.Timestamp(date_values[prev])).days
                base.iloc[pos, col_gap] = max(gap, 0)
                drifts.append(drift)

            rolling_var = pd.Series(drifts).rolling(window=3, min_periods=2).var().fillna(0.0)
            base.iloc[positions, col_var] = rolling_var.values

        base = base.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        return base, probs

    def transform_ports(self, probs: pd.DataFrame) -> np.ndarray:
        if self.svd_ is None:
            raise RuntimeError("Port basis has not been fitted.")
        return self.svd_.transform(probs.values).astype(np.float32)


# --- from notebook code cell 4
class ViolationCalibrator:
    """
    Map diagnostic metrics to [0,1] using calibration-only q50/q90 bounds.

    Important correction for A3:
    the aggregate A3 score is itself calibrated on the calibration partition.
    A threshold of 1.0 on the mean of three clipped components would require all
    components to be simultaneously maximal and can make A3 structurally inactive.
    """

    GROUPS = {
        "A1": ("entropy", "port_range_spread", "inverse_top_concentration"),
        "A2": ("jsd", "jaccard_instability", "cosine_drift"),
        "A3": ("cosine_drift", "drift_variance", "burst_cv"),
    }

    def __init__(self):
        self.bounds_: Dict[str, Tuple[float, float]] = {}
        self.aggregate_thresholds_: Dict[str, float] = {}

    @staticmethod
    def _metric_frame(daily: pd.DataFrame) -> pd.DataFrame:
        m = daily.copy()
        m["inverse_top_concentration"] = 1.0 - m["top_concentration"]
        return m

    def _scale(self, values: pd.Series, name: str) -> pd.Series:
        lo, hi = self.bounds_[name]
        return ((values.astype(float) - lo) / (hi - lo + EPS)).clip(0.0, 1.0)

    def _transform_with_fitted_bounds(self, daily: pd.DataFrame) -> pd.DataFrame:
        if not self.bounds_:
            raise RuntimeError("Violation calibrator has not been fitted.")
        m = self._metric_frame(daily)
        out = pd.DataFrame(index=daily.index)
        for assumption, cols in self.GROUPS.items():
            components = [self._scale(m[c], c) for c in cols]
            out[assumption] = pd.concat(components, axis=1).mean(axis=1)
        return out

    def fit(self, calibration_daily: pd.DataFrame):
        m = self._metric_frame(calibration_daily)

        # Component-level scaling bounds are learned only on calibration traffic.
        for cols in self.GROUPS.values():
            for col in cols:
                if col not in self.bounds_:
                    lo = float(m[col].quantile(0.50))
                    hi = float(m[col].quantile(0.90))
                    if not np.isfinite(hi) or hi <= lo:
                        hi = lo + max(float(m[col].std()), 1e-6)
                    self.bounds_[col] = (lo, hi)

        # Calibrate the aggregate A3 score directly after component scaling.
        calibration_scores = self._transform_with_fitted_bounds(calibration_daily)
        a3_values = calibration_scores["A3"].replace([np.inf, -np.inf], np.nan).dropna()
        if a3_values.empty:
            raise RuntimeError("Cannot calibrate A3: calibration A3 scores are empty.")

        threshold = float(a3_values.quantile(CFG.a3_aggregate_quantile))
        if not np.isfinite(threshold):
            raise RuntimeError("Cannot calibrate A3: aggregate threshold is not finite.")

        self.aggregate_thresholds_["A3"] = threshold
        return self

    def transform(self, daily: pd.DataFrame) -> pd.DataFrame:
        return self._transform_with_fitted_bounds(daily)


# --- from notebook code cell 5
SCALAR_FEATURES = [
    "log_req_count",
    "log_uniq_ports",
    "entropy",
    "top_concentration",
    "port_range_spread",
    "burst_cv",
    "burst_peak",
    "jsd",
    "jaccard_instability",
    "cosine_drift",
    "gap_days",
    "drift_variance",
]


# --- from notebook code cell 5
def sharpen_port_profiles(probs: pd.DataFrame, a1_score: pd.Series) -> pd.DataFrame:
    """A1 regulation: suppress diffuse tails without consulting actor labels."""
    P = probs.values.astype(np.float64)
    score = a1_score.reindex(probs.index).fillna(0.0).values
    exponent = 1.0 + CFG.a1_sharpen_strength * score
    regulated = np.power(P + EPS, exponent[:, None])
    regulated /= regulated.sum(axis=1, keepdims=True) + EPS
    return pd.DataFrame(regulated, index=probs.index, columns=probs.columns)


# --- from notebook code cell 5
def build_feature_matrix(
    daily: pd.DataFrame,
    probs: pd.DataFrame,
    enable_a1: bool,
    scores: pd.DataFrame,
) -> np.ndarray:
    p_used = sharpen_port_profiles(probs, scores["A1"]) if enable_a1 else probs

    scalars = daily[SCALAR_FEATURES].copy()
    if enable_a1:
        P = p_used.values
        scalars["entropy"] = _row_entropy(P)
        scalars["top_concentration"] = P.max(axis=1)

    port_latent = factory.transform_ports(p_used)
    X = np.hstack([scalars.values.astype(np.float32), port_latent])
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)


# --- from notebook code cell 5
class TorchAutoencoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, latent_dim: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z), z


# --- from notebook code cell 5
class SharedEncoder:
    """One encoder per seed; reused unchanged by every ablation variant."""

    def __init__(self, seed: int):
        self.seed = int(seed)
        self.scaler = StandardScaler()
        self.model = None
        self.pca = None
        self.device = "cpu"

    def fit(self, X: np.ndarray):
        Xs = self.scaler.fit_transform(X).astype(np.float32)

        if CFG.encoder_kind == "pca":
            n = min(CFG.encoder_latent_dim, Xs.shape[0] - 1, Xs.shape[1])
            self.pca = PCA(n_components=max(2, n), random_state=self.seed).fit(Xs)
            return self

        if CFG.encoder_kind != "autoencoder":
            raise ValueError("encoder_kind must be 'autoencoder' or 'pca'.")
        if not TORCH_AVAILABLE:
            raise RuntimeError(
                "PyTorch is required for encoder_kind='autoencoder'. "
                "Install PyTorch or explicitly set encoder_kind='pca'."
            )

        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        model = TorchAutoencoder(
            input_dim=Xs.shape[1],
            hidden_dim=CFG.encoder_hidden_dim,
            latent_dim=CFG.encoder_latent_dim,
        ).to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=CFG.encoder_lr, weight_decay=1e-5)
        criterion = nn.MSELoss()

        tensor = torch.tensor(Xs, dtype=torch.float32)
        generator = torch.Generator().manual_seed(self.seed)
        loader = DataLoader(
            TensorDataset(tensor),
            batch_size=min(CFG.encoder_batch_size, len(tensor)),
            shuffle=True,
            generator=generator,
        )

        model.train()
        for _ in range(CFG.encoder_epochs):
            for (batch,) in loader:
                batch = batch.to(self.device)
                optimizer.zero_grad(set_to_none=True)
                reconstruction, _ = model(batch)
                loss = criterion(reconstruction, batch)
                loss.backward()
                optimizer.step()

        self.model = model.eval()
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        Xs = self.scaler.transform(X).astype(np.float32)
        if self.pca is not None:
            return self.pca.transform(Xs).astype(np.float32)
        if self.model is None:
            raise RuntimeError("Encoder is not fitted.")
        with torch.no_grad():
            tensor = torch.tensor(Xs, dtype=torch.float32, device=self.device)
            Z = self.model.encoder(tensor).cpu().numpy()
        return Z.astype(np.float32)


# --- from notebook code cell 6
def apply_a2_temporal_smoothing(
    Z: np.ndarray,
    index: pd.MultiIndex,
    a2_scores: pd.Series,
) -> np.ndarray:
    """Violation-conditioned causal EWMA within each IP."""
    out = np.asarray(Z, dtype=float).copy()
    dates = index.get_level_values("date").to_numpy()
    ips = index.get_level_values("src_ip").to_numpy()
    scores = a2_scores.reindex(index).fillna(0.0).values

    for ip in pd.unique(ips):
        positions = np.flatnonzero(ips == ip)
        positions = positions[np.argsort(dates[positions])]
        if len(positions) < 2:
            continue
        state = out[positions[0]].copy()
        out[positions[0]] = state
        for pos in positions[1:]:
            alpha = 1.0 - CFG.a2_smoothing_strength * float(scores[pos])
            alpha = float(np.clip(alpha, CFG.a2_min_alpha, 1.0))
            state = alpha * out[pos] + (1.0 - alpha) * state
            out[pos] = state
    return out.astype(np.float32)


# --- from notebook code cell 6
def persistent_change_episode_starts(
    scores: np.ndarray,
    threshold: float,
    persistence_windows: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return raw threshold crossings and starts of persistent crossing episodes.

    A persistent episode starts when the aggregate A3 score remains at or above
    the calibration-derived threshold for `persistence_windows` consecutive
    observations. Overlapping rolling windows are collapsed into one episode.
    """
    values = np.asarray(scores, dtype=float)
    above = np.isfinite(values) & (values >= float(threshold) - A3_TOLERANCE)
    raw_crossings = np.flatnonzero(above)

    persistence = max(1, int(persistence_windows))
    if persistence == 1:
        persistent = above
    else:
        rolling_hits = (
            pd.Series(above.astype(np.int8))
            .rolling(window=persistence, min_periods=persistence)
            .sum()
            .eq(persistence)
            .to_numpy()
        )
        persistent = np.asarray(rolling_hits, dtype=bool)

    if not persistent.any():
        return raw_crossings, np.array([], dtype=int)

    episode_end_markers = persistent & np.r_[True, ~persistent[:-1]]
    episode_end_indices = np.flatnonzero(episode_end_markers)
    episode_starts = np.maximum(0, episode_end_indices - persistence + 1)
    return raw_crossings, episode_starts.astype(int)


# --- from notebook code cell 6
def pool_ip_representations(
    Z: np.ndarray,
    daily: pd.DataFrame,
    a3_scores: pd.Series,
    enable_a3: bool,
) -> Tuple[np.ndarray, List[str], pd.DataFrame]:
    """
    Fixed output dimension for every variant:
      [global activity-weighted centroid || recent-regime centroid]

    Without A3, the recent-regime centroid equals the global centroid.
    With A3, the recent regime begins at the latest persistent change episode
    detected using the calibration-derived aggregate A3 threshold.
    """
    index = daily.index
    dates = index.get_level_values("date").to_numpy()
    ips_arr = index.get_level_values("src_ip").to_numpy()
    weights_all = np.log1p(daily["req_count"].values.astype(float))
    a3 = a3_scores.reindex(index).fillna(0.0).values

    rows, ips, regime_rows = [], [], []
    for ip in pd.unique(ips_arr):
        positions = np.flatnonzero(ips_arr == ip)
        positions = positions[np.argsort(dates[positions])]
        z_ip = Z[positions]
        w_ip = weights_all[positions]
        global_centroid = np.average(z_ip, axis=0, weights=np.maximum(w_ip, EPS))

        regime_start = 0
        raw_crossings = np.array([], dtype=int)
        episode_starts = np.array([], dtype=int)

        if enable_a3 and len(positions) > 1:
            raw_crossings, episode_starts = persistent_change_episode_starts(
                a3[positions],
                threshold=A3_SCORE_THRESHOLD,
                persistence_windows=CFG.a3_persistence_windows,
            )
            if len(episode_starts):
                regime_start = int(episode_starts[-1])
                # Preserve a minimally estimable recent regime.
                latest_allowed_start = max(0, len(positions) - CFG.a3_min_recent_windows)
                regime_start = min(regime_start, latest_allowed_start)

        recent_positions = np.arange(regime_start, len(positions))
        recent_centroid = np.average(
            z_ip[recent_positions],
            axis=0,
            weights=np.maximum(w_ip[recent_positions], EPS),
        )

        vector = np.concatenate([global_centroid, recent_centroid])
        rows.append(vector)
        ips.append(str(ip))

        start_date = pd.Timestamp(dates[positions[regime_start]]).date()
        regime_rows.append(
            {
                "src_ip": str(ip),
                "Windows": len(positions),
                "A3_Enabled": int(enable_a3),
                "A3_Threshold": A3_SCORE_THRESHOLD,
                "A3_Persistence_Windows": int(CFG.a3_persistence_windows),
                "A3_Max_Score": float(np.max(a3[positions])) if len(positions) else np.nan,
                "Raw_Threshold_Crossings": int(len(raw_crossings)) if enable_a3 else 0,
                "Detected_Change_Points": int(len(episode_starts)) if enable_a3 else 0,
                "A3_Activated": int(enable_a3 and len(episode_starts) > 0),
                "Recent_Regime_Start_Index": int(regime_start),
                "Recent_Regime_Start_Date": str(start_date),
                "Recent_Regime_Windows": int(len(recent_positions)),
            }
        )

    X_ip = normalize(np.asarray(rows, dtype=np.float32))
    return X_ip, ips, pd.DataFrame(regime_rows)


# --- from notebook code cell 6
def make_variant_representation(
    encoder: SharedEncoder,
    enabled: Sequence[str],
    partition: str,
):
    enabled = set(enabled)
    if partition == "calibration":
        X = X_cal_a1 if "A1" in enabled else X_cal_unregulated
        daily, scores = cal_daily, cal_scores
    elif partition == "holdout":
        X = X_eval_a1 if "A1" in enabled else X_eval_unregulated
        daily, scores = eval_daily, eval_scores
    else:
        raise ValueError("partition must be calibration or holdout")

    Z = encoder.transform(X)
    if "A2" in enabled:
        Z = apply_a2_temporal_smoothing(Z, daily.index, scores["A2"])
    X_ip, ips, regime_info = pool_ip_representations(
        Z, daily, scores["A3"], enable_a3=("A3" in enabled)
    )
    return X_ip, ips, regime_info


# --- from notebook code cell 7
def safe_silhouette(X: np.ndarray, labels: np.ndarray, seed: int) -> float:
    unique = np.unique(labels)
    if len(unique) < 2 or len(unique) >= len(labels):
        return np.nan
    sample_size = min(CFG.silhouette_sample_size, len(X))
    kwargs = {}
    if sample_size < len(X):
        kwargs = {"sample_size": sample_size, "random_state": seed}
    return float(silhouette_score(X, labels, metric="cosine", **kwargs))


# --- from notebook code cell 7
def select_k_on_calibration(X: np.ndarray, seed: int) -> Tuple[int, pd.DataFrame]:
    rows = []
    upper = min(CFG.k_max, len(X) - 1)
    for k in range(CFG.k_min, upper + 1):
        labels = KMeans(n_clusters=k, n_init=CFG.k_selection_n_init, random_state=seed).fit_predict(X)
        rows.append({"K": k, "Silhouette": safe_silhouette(X, labels, seed)})
    curve = pd.DataFrame(rows).dropna()
    if curve.empty:
        raise RuntimeError("Unable to select K on calibration representations.")
    best_k = int(curve.sort_values(["Silhouette", "K"], ascending=[False, True]).iloc[0]["K"])
    return best_k, curve


# --- from notebook code cell 7
def purity_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    table = pd.crosstab(pd.Series(y_true, name="true"), pd.Series(y_pred, name="pred"))
    if table.empty:
        return np.nan
    return float(table.max(axis=0).sum() / table.to_numpy().sum())


# --- from notebook code cell 7
def evaluate_clustering(
    X: np.ndarray,
    labels: np.ndarray,
    ips: Sequence[str],
    seed: int,
    variant: str,
) -> Tuple[dict, pd.DataFrame]:
    ips = list(map(str, ips))
    sil_samples = np.full(len(X), np.nan)
    if 1 < len(np.unique(labels)) < len(labels):
        sil_samples = silhouette_samples(X, labels, metric="cosine")

    row = {
        "Seed": seed,
        "Variant": variant,
        "N_IPs": len(ips),
        "Clusters": int(len(np.unique(labels))),
        "Silhouette": float(np.nanmean(sil_samples)),
        "Negative_Silhouette_Ratio": float(np.nanmean(sil_samples < 0)),
        "Davies_Bouldin": (
            float(davies_bouldin_score(X, labels))
            if 1 < len(np.unique(labels)) < len(labels) else np.nan
        ),
        "Calinski_Harabasz": (
            float(calinski_harabasz_score(X, labels))
            if 1 < len(np.unique(labels)) < len(labels) else np.nan
        ),
    }

    pred = pd.DataFrame(
        {"src_ip": ips, "cluster": labels.astype(int), "sample_silhouette": sil_samples}
    ).merge(label_audit, on="src_ip", how="left")
    eligible = pred[pred["label_status"].eq("eligible")].dropna(subset=["actor_label"]).copy()

    if len(eligible) >= 2 and eligible["actor_label"].nunique() >= 2:
        y_true = eligible["actor_label"].astype(str).values
        y_pred = eligible["cluster"].values
        row["AMI"] = float(adjusted_mutual_info_score(y_true, y_pred))
        row["ARI"] = float(adjusted_rand_score(y_true, y_pred))
        row["Purity"] = purity_score(y_true, y_pred)
        actor_frag = eligible.groupby("actor_label")["cluster"].nunique()
        row["Fragmentation"] = float(actor_frag.mean())
        row["Labeled_IPs"] = int(len(eligible))
        row["Actors"] = int(eligible["actor_label"].nunique())
    else:
        row.update(
            {
                "AMI": np.nan,
                "ARI": np.nan,
                "Purity": np.nan,
                "Fragmentation": np.nan,
                "Labeled_IPs": 0,
                "Actors": 0,
            }
        )

    actor_rows = []
    for actor, g in eligible.groupby("actor_label"):
        actor_rows.append(
            {
                "Seed": seed,
                "Variant": variant,
                "Actor": actor,
                "IPs": len(g),
                "Actor_Silhouette": float(g["sample_silhouette"].mean()),
                "Actor_Negative_Silhouette_Ratio": float((g["sample_silhouette"] < 0).mean()),
                "Actor_Fragmentation": int(g["cluster"].nunique()),
                "Dominant_Cluster_Share": float(g["cluster"].value_counts(normalize=True).max()),
            }
        )
    return row, pd.DataFrame(actor_rows)


# --- from notebook code cell 8
def build_ip_port_counts(
    data: pd.DataFrame,
    ip_order: Sequence[str] | None = None,
) -> Tuple[np.ndarray, List[str]]:
    """IP-level Bag-of-Ports using the calibration-fitted vocabulary."""
    work = data[["src_ip", "dst_port"]].copy()
    top_set = set(factory.top_ports_)
    work["port_token"] = np.where(
        work["dst_port"].isin(top_set),
        "p_" + work["dst_port"].astype(str),
        "p_OTHER",
    )
    counts = (
        work.groupby(["src_ip", "port_token"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=factory.port_columns_, fill_value=0)
    )
    if ip_order is None:
        ip_order = sorted(counts.index.astype(str))
    ip_order = list(map(str, ip_order))
    counts.index = counts.index.astype(str)
    counts = counts.reindex(ip_order, fill_value=0)
    return counts.to_numpy(dtype=np.float32), ip_order


# --- from notebook code cell 8
class SimpleBaselineFactory:
    """Fit all simple-baseline transformations on calibration traffic only."""

    def __init__(self):
        self.tfidf = TfidfTransformer(norm="l2", use_idf=True, smooth_idf=True)
        self.svd = None

    def fit(self, calibration_counts: np.ndarray):
        self.tfidf.fit(calibration_counts)
        X_tfidf = self.tfidf.transform(calibration_counts)
        n = min(CFG.simple_svd_dim, X_tfidf.shape[0] - 1, X_tfidf.shape[1] - 1)
        if n < 2:
            raise ValueError("Insufficient calibration variation for TF-IDF + SVD baseline.")
        self.svd = TruncatedSVD(n_components=int(n), random_state=0).fit(X_tfidf)
        return self

    @staticmethod
    def bag_of_ports(counts: np.ndarray) -> np.ndarray:
        return normalize(counts.astype(np.float32), norm="l2")

    def tfidf_svd(self, counts: np.ndarray) -> np.ndarray:
        if self.svd is None:
            raise RuntimeError("SimpleBaselineFactory has not been fitted.")
        X = self.tfidf.transform(counts)
        return normalize(self.svd.transform(X).astype(np.float32), norm="l2")


# --- from notebook code cell 8
def causal_ewma_latent(
    Z: np.ndarray,
    index: pd.MultiIndex,
    alpha: float,
    keep_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Unconditional causal EWMA within each IP; no actor labels are consulted."""
    out = np.asarray(Z, dtype=np.float32).copy()
    dates = index.get_level_values("date").to_numpy()
    ips = index.get_level_values("src_ip").to_numpy()
    if keep_mask is None:
        keep_mask = np.ones(len(out), dtype=bool)
    keep_mask = np.asarray(keep_mask, dtype=bool)

    for ip in pd.unique(ips):
        positions = np.flatnonzero((ips == ip) & keep_mask)
        positions = positions[np.argsort(dates[positions])]
        if len(positions) < 2:
            continue
        state = out[positions[0]].copy()
        out[positions[0]] = state
        for pos in positions[1:]:
            state = alpha * out[pos] + (1.0 - alpha) * state
            out[pos] = state
    return out


# --- from notebook code cell 8
def pool_classical_representation(
    Z: np.ndarray,
    daily: pd.DataFrame,
    keep_mask: np.ndarray | None = None,
) -> Tuple[np.ndarray, List[str], pd.DataFrame]:
    """
    Pool daily representations into a fixed dimension [centroid || centroid].

    H1/H3 are hard daily-window filters. If a filter removes every window for an
    IP, all windows for that IP are restored to preserve the fixed evaluation
    cohort. The fallback is label-free and is reported explicitly.
    """
    index = daily.index
    dates = index.get_level_values("date").to_numpy()
    ips_arr = index.get_level_values("src_ip").astype(str).to_numpy()
    weights_all = np.log1p(daily["req_count"].to_numpy(float))
    if keep_mask is None:
        keep_mask = np.ones(len(daily), dtype=bool)
    keep_mask = np.asarray(keep_mask, dtype=bool)

    rows, ips, audit_rows = [], [], []
    for ip in pd.unique(ips_arr):
        all_pos = np.flatnonzero(ips_arr == ip)
        all_pos = all_pos[np.argsort(dates[all_pos])]
        kept = all_pos[keep_mask[all_pos]]
        fallback = False
        if len(kept) == 0:
            kept = all_pos
            fallback = True
        centroid = np.average(
            Z[kept],
            axis=0,
            weights=np.maximum(weights_all[kept], EPS),
        )
        rows.append(np.concatenate([centroid, centroid]))
        ips.append(str(ip))
        audit_rows.append({
            "src_ip": str(ip),
            "Total_Windows": int(len(all_pos)),
            "Retained_Windows": int(len(kept)),
            "Retained_Rate": float(len(kept) / max(len(all_pos), 1)),
            "Fallback_All_Windows": int(fallback),
        })
    return normalize(np.asarray(rows, dtype=np.float32)), ips, pd.DataFrame(audit_rows)


# --- from notebook code cell 8
def make_backbone_control_representation(
    encoder: SharedEncoder,
    method: str,
    partition: str,
) -> Tuple[np.ndarray, List[str], pd.DataFrame]:
    if partition == "calibration":
        X_raw, daily = X_cal_unregulated, cal_daily
    elif partition == "holdout":
        X_raw, daily = X_eval_unregulated, eval_daily
    else:
        raise ValueError("partition must be calibration or holdout")

    if method == "Full AVF-HF":
        return make_variant_representation(encoder, ("A1", "A2", "A3"), partition)

    Z = encoder.transform(X_raw)
    entropy_keep = daily["entropy"].to_numpy(float) <= H1_ENTROPY_THRESHOLD
    stability_keep = daily["jsd"].to_numpy(float) <= H3_JSD_THRESHOLD
    keep = np.ones(len(daily), dtype=bool)

    if method == "Backbone + H1 entropy filtering":
        keep = entropy_keep
    elif method == "Backbone + H2 EWMA smoothing":
        Z = causal_ewma_latent(Z, daily.index, CFG.h2_ewma_alpha)
    elif method == "Backbone + H3 stability filtering":
        keep = stability_keep
    elif method == "Backbone + H4 combined preprocessing":
        keep = entropy_keep & stability_keep
        Z = causal_ewma_latent(Z, daily.index, CFG.h2_ewma_alpha, keep_mask=keep)
    elif method != "Backbone without regulation":
        raise KeyError(f"Unknown fixed-backbone method: {method}")

    return pool_classical_representation(Z, daily, keep)
