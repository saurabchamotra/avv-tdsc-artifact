#!/usr/bin/env python3
"""
LEGACY: earlier AVF-HF pipeline built on fixed thresholds (legacy/src). The paper does not use it;
the current method is scripts/fixed_backbone_reference.py, run by scripts/run_full_pipeline.py.

End-to-end AVF-HF pipeline runner, implementing Algorithm 1 in full.

    AVF diagnostic stage  (lines 1-10): base features, port sequences,
                                          A1/A2/A3 indicators
    AVF-HF downstream stage (lines 11-16): regime detection, regulation,
                                             autoencoder, clustering

Optionally also runs the i-DarkVec baseline (Sec. V-B exact config)
on the same cohort for the Table VII/XI-style comparison point.

Usage:
    python legacy/run_full_pipeline_legacy.py \
        --data data/sample/sample_data_asiaccs_sanitized.csv \
        --calibration-end 2024-04-23 \
        --outdir legacy/results/ \
        --with-idarkvec

Writes to <outdir>:
    diagnostics.csv          -- per-(day, remote_ip) A1-A3 indicator values
    regimes.csv               -- per-(day, remote_ip) violation flags
    cluster_assignments.csv   -- per-(day, remote_ip) cluster label + actor
    global_metrics.json       -- Silhouette / AMI / ARI / DBI / entropy
    per_actor_report.csv      -- Table VII/XII-style per-actor breakdown
    run_manifest.json         -- config, thresholds, k*, branch, seed, timings

    idarkvec/                 -- present only when --with-idarkvec is set;
                                  same file set, produced by the i-DarkVec
                                  baseline (Sec. V-B) on the same cohort
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))   # legacy/src

from src.assumptions.indicators import compute_indicators
from src.assumptions.thresholds import calibrate_thresholds
from src.clustering.autoencoder import NumpyAutoencoder
from src.clustering.cluster import cluster as run_cluster
from src.clustering.cluster import select_k_and_branch
from src.clustering.regulation import avf_regime, regulate
from src.embeddings.features import build_base_features
from src.embeddings.idarkvec import IDARKVEC_CONFIG, build_idarkvec_embeddings
from src.embeddings.psse import train_psse
from src.utils.io import apply_minimum_support_filter, chronological_split, load_telescope_csv
from src.utils.metrics import global_metrics, per_actor_report


def run_avf_hf(df: pd.DataFrame, args, outdir: Path) -> dict:
    """AVF diagnostic stage + AVF-HF regulation/autoencoder/clustering
    stage -- Algorithm 1, complete."""
    t0 = time.time()

    df_calib, df_locked = chronological_split(df, args.calibration_end)
    print(f"      calibration partition: {len(df_calib):,} records "
          f"({df_calib['day'].min().date()} to {df_calib['day'].max().date()})")
    print(f"      locked partition:      {len(df_locked):,} records "
          f"({df_locked['day'].min().date()} to {df_locked['day'].max().date()})")

    print("[2/8] Building base (date, remote_ip) features ...")
    feat_base, port_seqs, top_ports = build_base_features(df, top_k_ports=args.top_k_ports)
    port_cols = [f"port_{p}" for p in top_ports]
    print(f"      {len(feat_base):,} (day, remote_ip) observations, "
          f"{len(port_cols)} Bag-of-Ports columns")

    print("[3/8] Training PSSE embedding (for A3 continuity) ...")
    psse = train_psse(port_seqs, vector_size=args.psse_dim, seed=args.seed)

    print("[4/8] Computing AVF diagnostic indicators (A1/A2/A3) ...")
    D = compute_indicators(feat_base, df, port_cols, psse)

    calib_keys = set(zip(df_calib["day"], df_calib["remote_ip"]))
    D_calib = D.loc[D.index.isin(calib_keys)]
    print(f"      calibrating thresholds on {len(D_calib):,} calibration-partition rows")
    gamma = calibrate_thresholds(D_calib)
    print(f"      Gamma = {gamma}")

    print("[5/8] Diagnosing regimes and regulating base features ...")
    R = avf_regime(D, gamma)
    feat_reg = regulate(feat_base, port_cols, R)
    print(f"      A1 gate active on {R['A1_gate'].mean() * 100:.2f}% of rows, "
          f"A2 violated on {R['A2_violated'].mean() * 100:.2f}%, "
          f"A3 violated on {R['A3_violated'].mean() * 100:.2f}%")

    print("[6/8] Training autoencoder and encoding latent representation ...")
    from sklearn.preprocessing import StandardScaler
    numeric_cols = ["req", "uniq"] + port_cols
    X = feat_reg[numeric_cols].fillna(feat_reg[numeric_cols].median()).values
    X = StandardScaler().fit_transform(X)

    ae = NumpyAutoencoder(input_dim=X.shape[1], latent_dim=args.latent_dim, seed=args.seed)
    ae.fit(X, epochs=args.ae_epochs, seed=args.seed, verbose=True)
    Z = ae.encode(X)

    print("[7/8] Selecting k* / branch on calibration partition and clustering ...")
    calib_mask = np.array([k in calib_keys for k in feat_reg.index])
    k_star, branch = select_k_and_branch(Z[calib_mask], seed=args.seed)
    print(f"      k* = {k_star}, branch = {branch}")
    labels = run_cluster(Z, k_star=k_star, branch=branch, seed=args.seed)

    print("[8/8] Scoring and writing outputs ...")
    actor_lookup = (
        df.groupby("remote_ip")["Threat_Actor"].agg(
            lambda s: s.mode().iloc[0] if s.notna().any() else np.nan
        )
    )
    row_actors = np.array([actor_lookup.get(ip, np.nan) for _, ip in feat_reg.index])

    metrics = global_metrics(Z, labels, row_actors)
    actor_table = per_actor_report(Z, labels, row_actors)

    outdir.mkdir(parents=True, exist_ok=True)
    D.to_csv(outdir / "diagnostics.csv")
    R.to_csv(outdir / "regimes.csv")

    assignments = pd.DataFrame({
        "day": [k[0] for k in feat_reg.index],
        "remote_ip": [k[1] for k in feat_reg.index],
        "cluster": labels,
        "Threat_Actor": row_actors,
    })
    assignments.to_csv(outdir / "cluster_assignments.csv", index=False)
    actor_table.to_csv(outdir / "per_actor_report.csv", index=False)

    with open(outdir / "global_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=float)

    manifest = dict(
        data=args.data, calibration_end=args.calibration_end,
        n_records=len(df), n_ips=int(df["remote_ip"].nunique()),
        n_observations=len(feat_reg), top_k_ports=args.top_k_ports,
        psse_dim=args.psse_dim, latent_dim=args.latent_dim,
        ae_epochs=args.ae_epochs, seed=args.seed,
        thresholds=dict(a1_entropy=gamma.a1_entropy, a1_entropy_gate=gamma.a1_entropy_gate,
                         a1_prs_broad=gamma.a1_prs_broad, a2_jsd=gamma.a2_jsd,
                         a3_percentile=gamma.a3_percentile, a3_stat=gamma.a3_stat),
        k_star=int(k_star), branch=branch,
        elapsed_seconds=round(time.time() - t0, 1),
    )
    with open(outdir / "run_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2, default=float)

    print(f"\nAVF-HF done in {manifest['elapsed_seconds']}s. Global metrics: {metrics}")
    return metrics


def run_idarkvec(df: pd.DataFrame, args, outdir: Path) -> dict:
    """i-DarkVec baseline -- Sec. V-B exact skip-gram config, evaluated
    on the same eligibility-filtered cohort for Table VII/XI comparison."""
    t0 = time.time()
    df_f = apply_minimum_support_filter(
        df, min_records_per_ip=args.min_support_ip,
        min_records_per_actor=args.min_support_actor,
    )
    print(f"      eligibility-filtered cohort: {len(df_f):,} records, "
          f"{df_f['remote_ip'].nunique():,} source IPs, "
          f"{df_f['Threat_Actor'].nunique(dropna=True)} actor classes")

    print(f"      training i-DarkVec skip-gram with config {IDARKVEC_CONFIG} ...")
    Z, ips = build_idarkvec_embeddings(df_f, seed=args.seed)

    actor_lookup = df_f.groupby("remote_ip")["Threat_Actor"].agg(
        lambda s: s.mode().iloc[0] if s.notna().any() else np.nan
    )
    actors = np.array([actor_lookup.get(ip, np.nan) for ip in ips])

    k_star, branch = select_k_and_branch(Z, seed=args.seed)
    labels = run_cluster(Z, k_star=k_star, branch=branch, seed=args.seed)

    metrics = global_metrics(Z, labels, actors)
    actor_table = per_actor_report(Z, labels, actors)

    outdir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"remote_ip": ips, "cluster": labels, "Threat_Actor": actors}).to_csv(
        outdir / "cluster_assignments.csv", index=False
    )
    actor_table.to_csv(outdir / "per_actor_report.csv", index=False)
    with open(outdir / "global_metrics.json", "w") as f:
        json.dump(dict(**metrics, k_star=int(k_star), branch=branch,
                        elapsed_seconds=round(time.time() - t0, 1)),
                   f, indent=2, default=float)

    print(f"i-DarkVec baseline done. k* = {k_star}, branch = {branch}. "
          f"Global metrics: {metrics}")
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/sample/sample_data_asiaccs_sanitized.csv")
    ap.add_argument("--calibration-end", default="2024-04-23",
                     help="Inclusive end date of the development/calibration partition (Sec. VII-A).")
    ap.add_argument("--outdir", default="legacy/results")
    ap.add_argument("--top-k-ports", type=int, default=50)
    ap.add_argument("--psse-dim", type=int, default=32)
    ap.add_argument("--latent-dim", type=int, default=16)
    ap.add_argument("--ae-epochs", type=int, default=150)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--with-idarkvec", action="store_true",
                     help="Also run the i-DarkVec baseline (Sec. V-B) on the "
                          "same cohort and write results/idarkvec/.")
    ap.add_argument("--min-support-ip", type=int, default=5)
    ap.add_argument("--min-support-actor", type=int, default=100)
    args = ap.parse_args()

    outdir = REPO_ROOT / args.outdir

    data_path = args.data if Path(args.data).is_absolute() else str(REPO_ROOT / args.data)
    print(f"[1/8] Loading {data_path} ...")
    df = load_telescope_csv(data_path)
    print(f"      {len(df):,} records, {df['remote_ip'].nunique():,} source IPs, "
          f"{df['Threat_Actor'].nunique(dropna=True)} labeled actor classes")

    run_avf_hf(df, args, outdir)

    if args.with_idarkvec:
        print("\nRunning i-DarkVec baseline for comparison ...")
        run_idarkvec(df, args, outdir / "idarkvec")

    print(f"\nOutputs written to {outdir}")


if __name__ == "__main__":
    main()
