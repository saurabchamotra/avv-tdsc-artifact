#!/usr/bin/env python3
"""
Render Table VI (frozen thresholds) and Table VII/XII-style per-actor
breakdowns from the artifacts written by run_full_pipeline.py
(including its optional --with-idarkvec baseline stage). This does
not re-run the pipeline; it only formats already-produced results.

Usage:
    python legacy/reproduce_tables.py --results legacy/results/
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="legacy/results")
    ap.add_argument("--idarkvec-results", default="legacy/results/idarkvec")
    args = ap.parse_args()

    results = Path(args.results)
    manifest_path = results / "run_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        print("=" * 70)
        print("Table VI-style: AVF diagnostic thresholds (frozen after calibration)")
        print("=" * 70)
        t = manifest["thresholds"]
        print(f"{'Assump.':<8}{'Rule':<45}{'Value'}")
        print(f"{'A1':<8}{'Entropy > tau with broad PRS':<45}{t['a1_entropy']}")
        print(f"{'A1-gate':<8}{'AVF-HF regulation activation (H > .)':<45}{t['a1_entropy_gate']}")
        print(f"{'A2':<8}{'JSD > tau_A2':<45}{t['a2_jsd']}")
        print(f"{'A3':<8}{'Drift stat > Dataset-I 90th pct':<45}{round(t['a3_stat'], 4)}")
        print()
        print(f"k* = {manifest['k_star']}, clustering branch = {manifest['branch']}, "
              f"observations = {manifest['n_observations']:,}")
        print()

    actor_report = results / "per_actor_report.csv"
    if actor_report.exists():
        print("=" * 70)
        print("Table VII/XII-style: AVF-HF per-actor clustering outcome (this run)")
        print("=" * 70)
        print(pd.read_csv(actor_report).to_string(index=False))
        print()

    global_metrics_path = results / "global_metrics.json"
    if global_metrics_path.exists():
        print("Global metrics (AVF-HF, this run):")
        print(json.dumps(json.loads(global_metrics_path.read_text()), indent=2))
        print()

    idarkvec = Path(args.idarkvec_results)
    idarkvec_actor_report = idarkvec / "per_actor_report.csv"
    if idarkvec_actor_report.exists():
        print("=" * 70)
        print("Table XI-style: i-DarkVec baseline per-actor clustering outcome (this run)")
        print("=" * 70)
        print(pd.read_csv(idarkvec_actor_report).to_string(index=False))
        print()

    idarkvec_metrics_path = idarkvec / "global_metrics.json"
    if idarkvec_metrics_path.exists():
        print("Global metrics (i-DarkVec, this run):")
        print(json.dumps(json.loads(idarkvec_metrics_path.read_text()), indent=2))

    print()
    print("NOTE: these tables are produced by re-executing the released code on the")
    print("released sanitized sample. Because this sample is a subset/sanitized view")
    print("of the full operational Dataset I (see data/sample/README.md), exact values")
    print("will not be numerically identical to the tables reported in the paper; they")
    print("are provided to demonstrate that the pipeline runs end-to-end and produces")
    print("real (non-fabricated) cluster assignments and diagnostics from real data.")


if __name__ == "__main__":
    main()
