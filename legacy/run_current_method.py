#!/usr/bin/env python3
"""
Default end-to-end run of the current AVF / AVF-HF method (scripts/fixed_backbone_reference.py).

The functions and all settings come unchanged from fixed_backbone_reference.py (its Config: 60 % chronological
calibration split, eligibility >= 5 records and >= 2 active days in the evaluation period, 256 ports, autoencoder
encoder, K chosen on calibration from 2..12 by silhouette, final KMeans n_init 20, seeds 11, 17, 23, 29, 31). This
script only supplies the top-level statements that run them, in the same order as
results/R3C4_C5_Matched_IP_Evaluation/matched_ip_evaluation.py:

    1. load and split the data chronologically (calibration = first 60 % of days)
    2. fit daily features and the AVF violation calibrator on the calibration period only
       (component bounds q50/q90; A3 threshold = calibration q90 of the aggregate A3 score)
    3. per seed: fit the shared encoder on calibration features, choose K on the calibration representation,
       build the AVF-HF holdout representation (A1 sharpening, A2 smoothing, A3 regime pooling), KMeans with K
    4. evaluate against the evaluation-only label audit (labels never enter steps 1-3)

Moved to legacy/ so that experiments/revision_r2/run_all.py is the single main command; the paper does not use the fixed-threshold pipeline in legacy/.

Usage:
    python legacy/run_current_method.py

Writes to <outdir>:
    cluster_assignments.csv  -- seed, src_ip, cluster (one row per evaluated source and seed)
    metrics_by_seed.csv      -- AMI / ARI / Purity / Silhouette / DBI / CH / fragmentation per seed
    per_actor_by_seed.csv    -- per-actor silhouette, fragmentation, dominant-cluster share per seed
    global_metrics.json      -- mean and SD over seeds
    run_manifest.json        -- data counts, calibration thresholds, K per seed, device, settings, timings
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import fixed_backbone_reference as R                      # noqa: E402

VARIANT = "AVF-HF (A1+A2+A3)"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", default="data/sample/sample_data_asiaccs_sanitized.csv")
    ap.add_argument("--outdir", default="legacy/results_current_default")
    args = ap.parse_args()
    t0 = time.time()
    CFG = R.CFG
    data_path = Path(args.data) if Path(args.data).is_absolute() else REPO_ROOT / args.data
    outdir = Path(args.outdir) if Path(args.outdir).is_absolute() else REPO_ROOT / args.outdir
    outdir.mkdir(parents=True, exist_ok=True)
    from sklearn.cluster import KMeans

    print(f"[1/4] Loading {data_path} ...")
    df = R.load_dataset(data_path)
    cal_df, eval_all, cutoff = R.chronological_split(df, CFG.calibration_fraction)
    ec = eval_all.groupby("src_ip").size()
    ed = eval_all.groupby("src_ip")["date"].nunique()
    cohort = sorted(set(ec[ec >= CFG.min_connections_per_ip].index) & set(ed[ed >= CFG.min_active_days_eval].index))
    eval_df = eval_all[eval_all["src_ip"].isin(cohort)].copy()
    print(f"      {len(df):,} records, {df['src_ip'].nunique():,} sources; calibration before {cutoff.date()} "
          f"({len(cal_df):,} records); evaluation cohort {len(cohort):,} sources ({len(eval_df):,} records)")

    print("[2/4] Fitting daily features and the AVF calibrator on the calibration period ...")
    factory = R.DailyFeatureFactory(CFG.top_ports, CFG.port_latent_dim).fit(cal_df)
    R.factory = factory
    cal_daily, cal_probs = factory.build_daily(cal_df)
    calibrator = R.ViolationCalibrator().fit(cal_daily)
    cal_scores = calibrator.transform(cal_daily)
    R.A3_SCORE_THRESHOLD = float(calibrator.aggregate_thresholds_["A3"])
    eval_daily, eval_probs = factory.build_daily(eval_df)
    eval_scores = calibrator.transform(eval_daily)
    R.cal_daily, R.eval_daily, R.cal_scores, R.eval_scores = cal_daily, eval_daily, cal_scores, eval_scores
    R.X_cal_unregulated = R.build_feature_matrix(cal_daily, cal_probs, False, None)
    R.X_cal_a1 = R.build_feature_matrix(cal_daily, cal_probs, True, cal_scores)
    R.X_eval_a1 = R.build_feature_matrix(eval_daily, eval_probs, True, eval_scores)
    R.X_eval_unregulated = R.build_feature_matrix(eval_daily, eval_probs, False, None)
    R.label_audit = R.build_label_audit(df)
    print(f"      A3 threshold (calibration q{CFG.a3_aggregate_quantile:.2f}) = {R.A3_SCORE_THRESHOLD:.4f}; "
          f"{len(cal_daily):,} calibration and {len(eval_daily):,} evaluation source-days")

    print(f"[3/4] Representing and clustering the evaluation cohort, seeds {list(CFG.seeds)} ...")
    rows, actors, assign, per_seed = [], [], [], {}
    for seed in CFG.seeds:
        ts = time.time()
        enc = R.SharedEncoder(seed).fit(R.X_cal_unregulated)
        Xc, _, _ = R.pool_classical_representation(enc.transform(R.X_cal_unregulated), cal_daily, None)
        k, _ = R.select_k_on_calibration(Xc, seed)
        Xa, ipa, regime = R.make_variant_representation(enc, ("A1", "A2", "A3"), "holdout")
        A = pd.DataFrame(Xa, index=pd.Index(ipa, name="src_ip")).reindex(cohort).dropna()
        X = A.to_numpy(np.float32)
        lab = KMeans(n_clusters=k, n_init=CFG.final_kmeans_n_init, random_state=seed).fit_predict(X)
        row, act = R.evaluate_clustering(X, lab, A.index.tolist(), seed, VARIANT)
        rows.append(row)
        actors.append(act)
        assign.append(pd.DataFrame({"seed": seed, "src_ip": A.index, "cluster": lab}))
        per_seed[seed] = dict(K=int(k), device=enc.device, sources_clustered=int(len(A)),
                              A3_activation_rate=float(regime["A3_Activated"].mean()),
                              seconds=round(time.time() - ts, 1))
        print(f"      seed {seed}: K = {k}, AMI {row['AMI']:.4f}, ARI {row['ARI']:.4f}, "
              f"silhouette {row['Silhouette']:.4f} ({per_seed[seed]['seconds']} s, {enc.device})")

    print("[4/4] Writing outputs ...")
    m = pd.DataFrame(rows)
    m.to_csv(outdir / "metrics_by_seed.csv", index=False)
    pd.concat(actors, ignore_index=True).to_csv(outdir / "per_actor_by_seed.csv", index=False)
    pd.concat(assign, ignore_index=True).to_csv(outdir / "cluster_assignments.csv", index=False)
    num = m.select_dtypes("number").drop(columns=["Seed"])
    summary = {c: dict(mean=float(num[c].mean()), sd=float(num[c].std(ddof=1))) for c in num.columns}
    (outdir / "global_metrics.json").write_text(json.dumps(dict(variant=VARIANT, seeds=list(CFG.seeds),
                                                                **summary), indent=2), encoding="utf-8")
    manifest = dict(method="scripts/fixed_backbone_reference.py (current AVF-HF)", data=str(args.data),
                    records=int(len(df)), sources=int(df["src_ip"].nunique()),
                    calibration_before=str(cutoff.date()), calibration_records=int(len(cal_df)),
                    evaluation_cohort_sources=len(cohort), evaluation_records=int(len(eval_df)),
                    calibration_source_days=int(len(cal_daily)), evaluation_source_days=int(len(eval_daily)),
                    thresholds=dict(component_bounds_q50_q90={k: list(v) for k, v in calibrator.bounds_.items()},
                                    A3_aggregate=R.A3_SCORE_THRESHOLD),
                    per_seed=per_seed, config=asdict(CFG), elapsed_seconds=round(time.time() - t0, 1))
    (outdir / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    print(f"\nDone in {manifest['elapsed_seconds']} s. Mean over seeds: AMI {summary['AMI']['mean']:.4f}, "
          f"ARI {summary['ARI']['mean']:.4f}, silhouette {summary['Silhouette']['mean']:.4f}. Outputs in {outdir}")


if __name__ == "__main__":
    main()
