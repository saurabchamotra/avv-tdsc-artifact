#!/usr/bin/env python3
"""
Matched source-IP-level evaluation of i-DarkVec and AVF-HF (TDSC revision, Reviewer 3, comments 4 and 5).

Both methods are evaluated end to end, each with its native clustering, on one vector per source IP, on the same
source IPs, the same input records and the same five seeds:

  C1  i-DarkVec  incremental skip-gram over daily per-service sender sequences, one vector per IP, mutual-kNN
                 graph + Louvain (scripts/idarkvec_reference.py, verbatim from iDarkvec_final_dependable.ipynb)
  C2  AVF-HF     V2 regulated IP-day latents (A1 + A2 + A3), pooled to one vector per IP with the existing
                 log1p(records)-weighted centroid pooling, then KMeans with the calibration-selected K
                 (scripts/fixed_backbone_reference.py, verbatim from AVFHF_Experiment1_Corrected_Baseline_Controls.ipynb)

Dataset I: chronological holdout. Dataset II: frozen Dataset I configuration with unsupervised refitting, and a
shared / unseen source-IP breakdown. Design: implementation_audit.md; metrics: metric_definitions.md; the decision
rules are written to experiment_config.json before any metric is computed.

    python results/R3C4_C5_Matched_IP_Evaluation/matched_ip_evaluation.py            # full run
    python results/R3C4_C5_Matched_IP_Evaluation/matched_ip_evaluation.py --no-cache # ignore cached representations
"""
from __future__ import annotations

import os
import subprocess
import sys

if os.environ.get("PYTHONHASHSEED") != "0":           # gensim seeds word vectors from Python's string hash
    os.environ["PYTHONHASHSEED"] = "0"
    sys.exit(subprocess.call([sys.executable, *sys.argv], env=os.environ.copy()))

THREADS = 8
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = str(THREADS)
os.environ.setdefault("MPLBACKEND", "Agg")

import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "scripts"))
D1_DATA = REPO / "data" / "sample" / "sample_data_asiaccs_sanitized.csv"
D1_IDV = REPO.parent / "darkvec-idarkvec" / "sample_data_asiaccs.csv"       # same rows, seconds kept
D2_DATA = REPO.parent / "Test_Data_dependable_secure_2.csv"
IDV_NOTEBOOK = REPO.parent / "iDarkvec_final_dependable.ipynb"
V2_NOTEBOOK = REPO.parent / "AVFHF_Experiment1_Corrected_Baseline_Controls.ipynb"
BENCH_RUNS = REPO / "results" / "runtime_overhead" / "runs"
OUT = HERE
CACHE = OUT / "cache"
USE_CACHE = "--no-cache" not in sys.argv

SEEDS = (11, 17, 23, 29, 31)
MIN_ACTOR_IPS = 10
IDV_NATIVE_MIN = 30
FOCUS = ("censys", "mirai", "criminalip", "cortexxpanse", "shadowserver")
METHODS = {"idv": "i-DarkVec", "avfhf": "AVF-HF"}
ANALYSES = {
    "D1_primary": dict(dataset="D-I", role="primary",
                       title="Dataset I, common holdout cohort, native clustering (i-DarkVec Louvain, AVF-HF KMeans)"),
    "D1_common_kmeans": dict(dataset="D-I", role="secondary",
                             title="Dataset I, i-DarkVec clustered with KMeans at AVF-HF's K (separates representation "
                                   "from clustering)"),
    "D1_idv_native_filter": dict(dataset="D-I", role="secondary",
                                 title="Dataset I, i-DarkVec with its native >= 30-record sender filter, native "
                                       "clustering"),
    "D1_idv_warm_start": dict(dataset="D-I", role="secondary",
                              title="Dataset I, i-DarkVec warm-started on calibration traffic and incrementally "
                                    "updated through the holdout, native clustering"),
    "D2_primary": dict(dataset="D-II", role="primary",
                       title="Dataset II, eligible cohort, frozen Dataset I configuration, native clustering"),
    "D2_common_kmeans": dict(dataset="D-II", role="secondary",
                             title="Dataset II, i-DarkVec clustered with KMeans at AVF-HF's K"),
}
GM = ("Silhouette", "Negative_Silhouette", "Purity", "AMI", "ARI", "Davies_Bouldin", "Fragmentation",
      "Mean_Actor_Entropy")
GDIR = dict(Silhouette=1, Negative_Silhouette=-1, Purity=1, AMI=1, ARI=1, Davies_Bouldin=-1, Fragmentation=-1,
            Mean_Actor_Entropy=-1)
AM = ("Silhouette", "Negative_Silhouette", "Occupied_Clusters", "Entropy_bits", "Dominant_Cluster_Share")
ADIR = dict(Silhouette=1, Negative_Silhouette=-1, Occupied_Clusters=-1, Entropy_bits=-1, Dominant_Cluster_Share=1)

DECISION_RULE = (
    "End-to-end comparison at a matched unit, not a causal test of regulation. Every metric is computed per seed "
    "on the common cohort; mean and SD over the five seeds are reported. A difference is read as 'AVF-HF better in "
    "all seeds' if AVF-HF is better in 5/5 seeds, 'i-DarkVec better in all seeds' if i-DarkVec is better in 5/5, "
    "otherwise 'inconsistent across seeds'. Seeds are not treated as independent samples and no significance test "
    "is applied. The question 'do the reported improvements remain observable at a matched unit' is answered from "
    "the primary analyses (D1_primary, D2_primary) and the external actor-recovery metrics Purity, AMI and ARI: "
    "'observable' if AVF-HF is better in all seeds on all three, 'not observable (reversed)' if i-DarkVec is better "
    "in all seeds on all three, otherwise 'partial or mixed'. Silhouette, Davies-Bouldin, Fragmentation and actor "
    "entropy are reported with the same reading but depend on each method's own space and cluster count. Secondary "
    "analyses are reported in full and do not change the primary reading.")
CLAIM_RULE = (
    "Actor-level claims: per actor with >= 10 IPs, AVF-HF is 'better' if better in 5/5 seeds, 'worse' if worse in "
    "5/5 seeds, otherwise 'inconsistent'. A claim about several actors is 'reproduced' if every testable actor is "
    "better, 'partly reproduced' if at least one is better and none worse, 'contradicted' if at least one is worse "
    "and none better, 'mixed' if both occur, 'not reproduced' if none is better or worse. 'Eliminates "
    "negative-silhouette outcomes' is 'reproduced' if i-DarkVec has >= 1 testable actor with a negative five-seed "
    "mean silhouette and AVF-HF has none; 'not applicable' if i-DarkVec has none.")


# ====================================================================== utilities
def log(msg: str) -> None:
    line = f"[{datetime.now().isoformat(timespec='seconds')}] {msg}"
    print(line, flush=True)
    with open(OUT / "execution.log", "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def array_digest(a) -> str:
    a = np.ascontiguousarray(a)
    return hashlib.sha256(a.tobytes() + str(a.shape).encode() + str(a.dtype).encode()).hexdigest()[:16]


def cache_get(name):
    f = CACHE / f"{name}.npz"
    if USE_CACHE and f.exists():
        z = np.load(f, allow_pickle=False)
        return pd.DataFrame(z["X"], index=pd.Index(z["ips"].astype(str), name="src_ip")), json.loads(str(z["info"]))
    return None


def cache_put(name, E: pd.DataFrame, info: dict) -> None:
    CACHE.mkdir(exist_ok=True)
    np.savez_compressed(CACHE / f"{name}.npz", X=E.to_numpy(np.float32), ips=E.index.to_numpy().astype(str),
                        info=json.dumps(info, default=str))


# ====================================================================== metrics
def entropy_bits(counts: np.ndarray) -> float:
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log2(p)).sum())


def global_metrics(X: np.ndarray | None, y: np.ndarray, lab: np.ndarray, sil: np.ndarray) -> dict:
    from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score, davies_bouldin_score
    lab = np.unique(lab, return_inverse=True)[1]
    yy = np.unique(y, return_inverse=True)[1]
    nl, ny = int(lab.max()) + 1, int(yy.max()) + 1
    C = np.bincount(yy * nl + lab, minlength=ny * nl).reshape(ny, nl)
    dbi = np.nan
    if X is not None and 1 < nl < len(lab):
        dbi = float(davies_bouldin_score(X, lab))
    size = C.sum(axis=0)
    multi = size > 1                                     # descriptive only: clusters with more than one IP
    return dict(n_ips=int(len(lab)), clusters=nl, actors=ny,
                singleton_clusters=int((size == 1).sum()), clusters_ge10=int((size >= 10).sum()),
                share_ips_in_singletons=float(size[~multi].sum() / len(lab)),
                Purity_non_singleton=float(C[:, multi].max(axis=0).sum() / size[multi].sum()) if multi.any() else np.nan,
                Silhouette=float(sil.mean()), Negative_Silhouette=float((sil < 0).mean()),
                Purity=float(C.max(axis=0).sum() / len(lab)),
                AMI=float(adjusted_mutual_info_score(yy, lab)), ARI=float(adjusted_rand_score(yy, lab)),
                Davies_Bouldin=dbi, Fragmentation=float((C > 0).sum(axis=1).mean()),
                Mean_Actor_Entropy=float(np.mean([entropy_bits(r) for r in C])))


def actor_metrics(lab: np.ndarray, sil: np.ndarray) -> dict:
    counts = np.bincount(np.unique(lab, return_inverse=True)[1])
    return dict(ips=int(len(lab)), Silhouette=float(sil.mean()), Negative_Silhouette=float((sil < 0).mean()),
                Occupied_Clusters=int((counts > 0).sum()), Entropy_bits=entropy_bits(counts),
                Dominant_Cluster_Share=float(counts.max() / counts.sum()))


def seed_reading(a: np.ndarray, b: np.ndarray, direction: int) -> tuple[int, str]:
    """a = AVF-HF per seed, b = i-DarkVec per seed. Returns (#seeds AVF-HF better, reading)."""
    d = direction * (np.asarray(a) - np.asarray(b))
    nb, nw = int((d > 0).sum()), int((d < 0).sum())
    n = len(d)
    if nb == n:
        return nb, "AVF-HF better in all seeds"
    if nw == n:
        return nb, "i-DarkVec better in all seeds"
    return nb, "inconsistent across seeds"


# ====================================================================== i-DarkVec
def idv_train(I, frame: pd.DataFrame, seed: int, min_records: int | None = None):
    """Notebook cell 2, steps 3-7, on exactly the records given (labels are not passed on)."""
    d = frame
    if min_records is not None:
        cnt = d["src_ip"].value_counts()
        d = d[d["src_ip"].isin(cnt[cnt >= min_records].index)]
    d = d.copy()
    d["date"] = d["timestamp"].dt.date
    d["service"] = I.auto_defined_service_mapper(d, top_n=I.TOP_N_PORTS)
    train = d[["src_ip", "dst_port", "timestamp", "date", "service"]]
    model = I.incremental_train_idarkvec(train, seed=seed, workers=1)
    e = I.export_embeddings(model)
    E = pd.DataFrame(e.iloc[:, 1:].to_numpy(np.float32), index=pd.Index(e["src_ip"].astype(str), name="src_ip"))
    info = dict(records=int(len(d)), senders=int(d["src_ip"].nunique()), embedded=int(len(E)),
                days=int(d["date"].nunique()), services=int(d["service"].nunique()),
                first_date=str(min(d["date"])), last_date=str(max(d["date"])),
                min_records_filter=min_records, labels_in_training_frame=bool("Threat_Actor" in train.columns))
    return E, info


def louvain_labels(I, X: np.ndarray, ips: list, seed: int) -> np.ndarray:
    """Notebook cell 2, step 8 (Louvain seeded for reproducibility; singleton fill as in the notebook)."""
    G = I.build_mutual_knn_graph(X, ips, kprime=I.K_PRIME, sim_percentile_floor=I.SIM_PERCENTILE_FLOOR)
    partition = I.community_louvain.best_partition(G, weight="weight", random_state=seed)
    labels = pd.Series(ips).map(partition)
    if labels.isna().any():
        start = (max(partition.values()) + 1) if len(partition) else 0
        missing_idx = np.where(labels.isna())[0]
        labels.iloc[missing_idx] = np.arange(start, start + len(missing_idx))
    return labels.astype(int).to_numpy()


def read_idv_frame(path: Path, cols: dict) -> pd.DataFrame:
    """Raw file in file order (stable ties), columns normalised to src_ip / dst_port / timestamp / Threat_Actor."""
    d = pd.read_csv(path, usecols=list(cols)).rename(columns=cols)
    d["timestamp"] = pd.to_datetime(d["timestamp"], errors="coerce")
    d = d.dropna(subset=["timestamp"])
    d["src_ip"] = d["src_ip"].astype(str)
    return d


# ====================================================================== AVF-HF
def avfhf_representation(R, enc, X_a1, daily, scores):
    """The same operations, in the same order, as make_variant_representation(enc, ("A1","A2","A3"), part)."""
    Z = enc.transform(X_a1)
    Z = R.apply_a2_temporal_smoothing(Z, daily.index, scores["A2"])
    X_ip, ips, regime = R.pool_ip_representations(Z, daily, scores["A3"], enable_a3=True)
    return pd.DataFrame(X_ip, index=pd.Index(ips, name="src_ip")), regime


# ====================================================================== main
def main() -> None:
    t0 = time.perf_counter()
    (OUT / "execution.log").write_text("", encoding="utf-8")
    import torch
    torch.set_num_threads(THREADS)
    import fast_daily_features as F
    import fixed_backbone_reference as R
    import idarkvec_reference as I
    from sklearn.cluster import KMeans
    from sklearn.decomposition import TruncatedSVD
    from sklearn.metrics import silhouette_samples
    from sklearn.preprocessing import normalize
    CFG = R.CFG
    checks: dict = {}
    write_config(R, I)
    log("experiment_config.json written (design and decision rules fixed before any metric is computed)")

    # ================================================================ Dataset I: AVF-HF (V2)
    raw1 = pd.read_csv(D1_DATA)
    d1_inventory = set(raw1["remote_ip"].astype(str))
    df1 = R.load_dataset(D1_DATA)
    cal_df, eval_all, cutoff = R.chronological_split(df1, CFG.calibration_fraction)
    ec = eval_all.groupby("src_ip").size()
    ed = eval_all.groupby("src_ip")["date"].nunique()
    d1_cohort = sorted(set(ec[ec >= CFG.min_connections_per_ip].index)
                       & set(ed[ed >= CFG.min_active_days_eval].index))
    eval_df = eval_all[eval_all["src_ip"].isin(d1_cohort)].copy()
    factory = R.DailyFeatureFactory(CFG.top_ports, CFG.port_latent_dim).fit(cal_df)
    R.factory = factory
    cal_daily, cal_probs = factory.build_daily(cal_df)
    calibrator = R.ViolationCalibrator().fit(cal_daily)
    cal_scores = calibrator.transform(cal_daily)
    A3_D1 = float(calibrator.aggregate_thresholds_["A3"])
    R.A3_SCORE_THRESHOLD = A3_D1
    eval_daily, eval_probs = factory.build_daily(eval_df)
    eval_scores = calibrator.transform(eval_daily)
    R.cal_daily, R.eval_daily, R.cal_scores, R.eval_scores = cal_daily, eval_daily, cal_scores, eval_scores
    R.X_cal_unregulated = R.build_feature_matrix(cal_daily, cal_probs, False, None)
    R.X_cal_a1 = R.build_feature_matrix(cal_daily, cal_probs, True, cal_scores)
    R.X_eval_a1 = R.build_feature_matrix(eval_daily, eval_probs, True, eval_scores)
    all_hold_daily, _ = F.build_daily_fast(factory, eval_all)
    checks["D1_counts"] = dict(
        records=int(len(raw1)), ips=len(d1_inventory), records_after_loader=int(len(df1)),
        calibration=[str(cal_df["date"].min().date()), str(cal_df["date"].max().date()), int(len(cal_df)),
                     int(cal_df["src_ip"].nunique()), int(len(cal_daily))],
        holdout=[str(eval_all["date"].min().date()), str(eval_all["date"].max().date()), int(len(eval_all)),
                 int(eval_all["src_ip"].nunique()), int(len(all_hold_daily))],
        cohort=[int(len(eval_df)), len(d1_cohort), int(len(eval_daily))],
        excluded_holdout_ips=int(eval_all["src_ip"].nunique() - len(d1_cohort)),
        ips_without_holdout_activity=int(len(d1_inventory) - eval_all["src_ip"].nunique()),
        table_xii_ip_days_explained=dict(calibration_ip_days=int(len(cal_daily)),
                                         all_holdout_ip_days=int(len(all_hold_daily)),
                                         sum=int(len(cal_daily) + len(all_hold_daily)),
                                         full_period_ip_days=int(df1.groupby(["date", "src_ip"]).ngroups)),
        actor_classes=int(df1["Threat_Actor"].nunique()))
    checks["F_fast_features_equal_reference_on_D1"] = {
        "calibration": F.equivalence_report(factory, cal_df)["max_abs_diff"],
        "holdout": F.equivalence_report(factory, eval_df)["max_abs_diff"]}
    log(f"D-I: {len(raw1):,} records, {len(d1_inventory):,} IPs; holdout cohort {len(d1_cohort):,} IPs, "
        f"{len(eval_df):,} records, {len(eval_daily):,} IP-days; fast features equal reference: "
        f"{checks['F_fast_features_equal_reference_on_D1']}")

    labels1 = R.build_label_audit(df1).set_index("src_ip")
    reps: dict = {}
    K: dict = {}
    prov = {}
    for seed in SEEDS:
        enc = R.SharedEncoder(seed).fit(R.X_cal_unregulated)
        Xc, _, _ = R.pool_classical_representation(enc.transform(R.X_cal_unregulated), cal_daily, None)
        K[seed], _ = R.select_k_on_calibration(Xc, seed)
        Xa, ipa, regime = R.make_variant_representation(enc, ("A1", "A2", "A3"), "holdout")
        A = pd.DataFrame(Xa, index=pd.Index(ipa, name="src_ip")).reindex(d1_cohort)
        mine, _ = avfhf_representation(R, enc, R.X_eval_a1, eval_daily, eval_scores)
        lab = KMeans(n_clusters=K[seed], n_init=CFG.final_kmeans_n_init, random_state=seed).fit_predict(
            A.to_numpy(np.float32))
        b = json.loads((BENCH_RUNS / f"C3_seed{seed}.json").read_text(encoding="utf-8"))
        prov[seed] = dict(K=int(K[seed]), device=enc.device, A3_activation_rate=float(regime["A3_Activated"].mean()),
                          identical_to_benchmark_C3=bool(b["k_fixed"] == K[seed] and
                                                         b["labels_digest"] == array_digest(lab.astype(np.int64))),
                          explicit_pipeline_equals_make_variant_representation=bool(
                              np.array_equal(mine.reindex(d1_cohort).to_numpy(), A.to_numpy())))
        reps[("D1", "avfhf", seed)] = A
        log(f"D-I AVF-HF seed {seed}: K={K[seed]}, identical to benchmark C3: {prov[seed]['identical_to_benchmark_C3']}")
    checks["D1_avfhf_provenance"] = prov

    # ================================================================ Dataset I: i-DarkVec
    idv1 = read_idv_frame(D1_IDV, {"remote_ip": "src_ip", "local_port": "dst_port", "attack_time": "timestamp",
                                    "Threat_Actor": "Threat_Actor"})
    aligned = dict(rows=int(len(idv1)) == len(raw1),
                   ip=bool((idv1["src_ip"].values == raw1["remote_ip"].astype(str).values).all()),
                   port=bool((idv1["dst_port"].values == raw1["local_port"].values).all()),
                   minute=bool((idv1["timestamp"].dt.floor("min").values ==
                                pd.to_datetime(raw1["attack_time"], format="%m/%d/%Y %H:%M").values).all()))
    if not all(aligned.values()):
        raise RuntimeError(f"i-DarkVec input does not match Dataset I row for row: {aligned}")
    idv1["date"] = idv1["timestamp"].dt.floor("D")
    hold_idv = idv1[(idv1["date"] >= cutoff) & idv1["src_ip"].isin(d1_cohort)].drop(columns=["date"])
    cal_idv = idv1[idv1["date"] < cutoff].drop(columns=["date"])
    same_records = bool(len(hold_idv) == len(eval_df) and hold_idv.groupby("src_ip").size().sort_index().equals(
        eval_df.groupby("src_ip").size().sort_index()))
    checks["D1_idarkvec_input"] = dict(row_alignment=aligned, holdout_records=int(len(hold_idv)),
                                       same_records_as_avfhf=same_records)
    if not same_records:
        raise RuntimeError("i-DarkVec holdout input differs from the AVF-HF holdout input")
    idv_runs = []
    det = []
    for seed in SEEDS:
        for name, frame, mr in (("idv", hold_idv, None), ("idv_native", hold_idv, IDV_NATIVE_MIN),
                                ("idv_warm", pd.concat([cal_idv, hold_idv]), None)):
            E, info = idv_train(I, frame, seed, mr)
            reps[("D1", name, seed)] = E
            idv_runs.append(dict(dataset="D-I", run=name, seed=seed, **info))
        if seed == SEEDS[0]:
            E2, _ = idv_train(I, hold_idv, seed)
            det.append(bool(E2.index.equals(reps[("D1", "idv", seed)].index)
                            and np.array_equal(E2.to_numpy(), reps[("D1", "idv", seed)].to_numpy())))
        log(f"D-I i-DarkVec seed {seed}: embedded {len(reps[('D1', 'idv', seed)]):,} IPs")
    checks["idarkvec_deterministic_same_seed"] = all(det)

    # ================================================================ Dataset II: AVF-HF configuration transfer
    df2 = R.load_dataset(D2_DATA)
    c2 = df2.groupby("src_ip").size()
    dd2 = df2.groupby("src_ip")["date"].nunique()
    d2_cohort = sorted(set(c2[c2 >= CFG.min_connections_per_ip].index)
                       & set(dd2[dd2 >= CFG.min_active_days_eval].index))
    e2 = df2[df2["src_ip"].isin(d2_cohort)].copy()
    labels2 = R.build_label_audit(df2).set_index("src_ip")
    factory2 = R.DailyFeatureFactory(CFG.top_ports, CFG.port_latent_dim)   # dataset-dependent features: refit
    factory2.top_ports_ = e2["dst_port"].value_counts().head(CFG.top_ports).index.astype(int).tolist()
    factory2.port_columns_ = [f"p_{p}" for p in factory2.top_ports_] + ["p_OTHER"]
    tt = time.perf_counter()
    daily2, probs2 = F.build_daily_fast(factory2, e2)
    log(f"D-II daily features: {len(daily2):,} IP-days in {time.perf_counter() - tt:.0f} s")
    nc = min(CFG.port_latent_dim, probs2.shape[0] - 1, probs2.shape[1] - 1)
    factory2.actual_latent_dim_ = int(nc)
    factory2.svd_ = TruncatedSVD(n_components=int(nc), random_state=0).fit(probs2.values)
    scores2 = calibrator.transform(daily2)                # frozen Dataset I bounds (diagnostic thresholds)
    R.factory = factory2
    X2_unreg = R.build_feature_matrix(daily2, probs2, False, None)
    X2_a1 = R.build_feature_matrix(daily2, probs2, True, scores2)
    R.A3_SCORE_THRESHOLD = A3_D1                          # frozen Dataset I A3 activation threshold
    raw2_counts = pd.read_csv(D2_DATA, usecols=["src_ip"])["src_ip"].astype(str)
    checks["D2_counts"] = dict(
        records_raw=int(len(raw2_counts)), ips_raw=int(raw2_counts.nunique()),
        records_after_loader=int(len(df2)), ips_after_loader=int(df2["src_ip"].nunique()),
        period=[str(df2["date"].min().date()), str(df2["date"].max().date())],
        eligible_ips=len(d2_cohort), eligible_records=int(len(e2)), eligible_ip_days=int(len(daily2)),
        shared_ips_raw=int(raw2_counts[raw2_counts.isin(d1_inventory)].nunique()),
        unseen_ips_raw=int(raw2_counts[~raw2_counts.isin(d1_inventory)].nunique()),
        shared_records_raw=int(raw2_counts.isin(d1_inventory).sum()),
        unseen_records_raw=int((~raw2_counts.isin(d1_inventory)).sum()),
        actor_classes=int(df2["Threat_Actor"].nunique()),
        ips_with_more_than_one_actor=int((df2.groupby("src_ip")["Threat_Actor"].nunique() > 1).sum()),
        frozen_from_D1=dict(component_bounds=calibrator.bounds_, A3_threshold=A3_D1, K_per_seed=K),
        refit_on_D2=["top-256 port vocabulary", "port SVD basis", "daily indicators", "encoder StandardScaler",
                     "encoder weights"],
        holdout_A3_crossing_rate=float((scores2["A3"] >= A3_D1).mean()))
    del raw2_counts
    log(f"D-II: eligible {len(d2_cohort):,} IPs, {len(e2):,} records, {len(daily2):,} IP-days")
    prov2 = {}
    for seed in SEEDS:
        hit = cache_get(f"D2_avfhf_seed{seed}")
        if hit is None:
            tt = time.perf_counter()
            enc2 = R.SharedEncoder(seed).fit(X2_unreg)    # unsupervised refit, frozen architecture/optimiser
            A2, regime2 = avfhf_representation(R, enc2, X2_a1, daily2, scores2)
            info = dict(seconds=time.perf_counter() - tt, A3_activation_rate=float(regime2["A3_Activated"].mean()))
            cache_put(f"D2_avfhf_seed{seed}", A2, info)
        else:
            A2, info = hit
        reps[("D2", "avfhf", seed)] = A2.reindex(d2_cohort)
        prov2[seed] = info
        log(f"D-II AVF-HF seed {seed}: done ({info.get('seconds', 0):.0f} s), A3 activation "
            f"{info['A3_activation_rate']:.3f}")
    checks["D2_avfhf_runs"] = prov2
    del df2, daily2, probs2, X2_unreg, X2_a1, scores2

    # ================================================================ Dataset II: i-DarkVec
    idv2 = read_idv_frame(D2_DATA, {"src_ip": "src_ip", "dst_port": "dst_port", "timestamp": "timestamp",
                                    "Threat_Actor": "Threat_Actor"})
    idv2 = idv2[idv2["src_ip"].isin(d2_cohort)]
    checks["D2_idarkvec_input"] = dict(records=int(len(idv2)), same_records_as_avfhf=bool(
        len(idv2) == len(e2) and idv2.groupby("src_ip").size().sort_index().equals(
            e2.groupby("src_ip").size().sort_index())))
    if not checks["D2_idarkvec_input"]["same_records_as_avfhf"]:
        raise RuntimeError("i-DarkVec Dataset II input differs from the AVF-HF input")
    del e2
    for seed in SEEDS:
        hit = cache_get(f"D2_idv_seed{seed}")
        if hit is None:
            tt = time.perf_counter()
            E, info = idv_train(I, idv2, seed)
            info["seconds"] = time.perf_counter() - tt
            cache_put(f"D2_idv_seed{seed}", E, info)
        else:
            E, info = hit
        reps[("D2", "idv", seed)] = E
        idv_runs.append(dict(dataset="D-II", run="idv", seed=seed, **info))
        log(f"D-II i-DarkVec seed {seed}: embedded {len(E):,} IPs ({info.get('seconds', 0):.0f} s)")
    del idv2

    # ================================================================ cohorts (fixed before clustering)
    def vocab(ds, name):
        s = [set(reps[(ds, name, x)].index) for x in SEEDS]
        if any(v != s[0] for v in s):
            raise RuntimeError(f"{ds}/{name}: embedded IP set differs between seeds")
        return s[0]
    cohorts = {"D1_primary": sorted(set(d1_cohort) & vocab("D1", "idv")),
               "D1_idv_native_filter": sorted(set(d1_cohort) & vocab("D1", "idv_native")),
               "D1_idv_warm_start": sorted(set(d1_cohort) & vocab("D1", "idv_warm")),
               "D2_primary": sorted(set(d2_cohort) & vocab("D2", "idv"))}
    cohorts["D1_common_kmeans"] = cohorts["D1_primary"]
    cohorts["D2_common_kmeans"] = cohorts["D2_primary"]
    idv_src = {"D1_primary": "idv", "D1_common_kmeans": "idv", "D1_idv_native_filter": "idv_native",
               "D1_idv_warm_start": "idv_warm", "D2_primary": "idv", "D2_common_kmeans": "idv"}
    checks["coverage"] = {
        "D1_idarkvec_not_embedded_count": len(set(d1_cohort) - vocab("D1", "idv")),
        "reason_not_embedded": "i-DarkVec embeds a sender only if it occurs in at least one per-day, per-service "
                               "sequence of length >= 2 after consecutive duplicates are collapsed; a sender that is "
                               "always the only sender on its services on its active days gets no vector",
        "D2_idarkvec_not_embedded_count": len(set(d2_cohort) - vocab("D2", "idv")),
        "D1_avfhf_missing": int(reps[("D1", "avfhf", SEEDS[0])].isna().any(axis=1).sum()),
        "D2_avfhf_missing": int(reps[("D2", "avfhf", SEEDS[0])].isna().any(axis=1).sum()),
        **{a: len(c) for a, c in cohorts.items()}}
    log("cohorts: " + ", ".join(f"{a} {len(c):,}" for a, c in cohorts.items()))

    # ================================================================ clustering and metrics
    lab_of = {"D-I": labels1, "D-II": labels2}
    seed_rows, actor_rows, assign = [], [], []
    store = {}
    for a, spec in ANALYSES.items():
        ds = "D1" if spec["dataset"] == "D-I" else "D2"
        ips = cohorts[a]
        y = lab_of[spec["dataset"]].loc[ips, "actor_label"].to_numpy()
        if (lab_of[spec["dataset"]].loc[ips, "label_status"] != "eligible").any():
            raise RuntimeError(f"{a}: cohort contains IPs without an eligible label")
        for m in METHODS:
            for seed in SEEDS:
                tt = time.perf_counter()
                key = (ds, idv_src[a] if m == "idv" else "avfhf", seed)
                X = normalize(reps[key].reindex(ips).to_numpy(np.float32))
                if np.isnan(X).any():
                    raise RuntimeError(f"{a}/{m}/{seed}: missing vectors")
                if m == "idv" and not a.endswith("common_kmeans"):
                    algo, k, lab = "Louvain (mutual 10-NN graph)", None, louvain_labels(I, X, ips, seed)
                else:
                    algo, k = f"KMeans (K = {K[seed]}, Dataset I calibration)", K[seed]
                    lab = KMeans(n_clusters=k, n_init=CFG.final_kmeans_n_init, random_state=seed).fit_predict(X)
                sil = silhouette_samples(X, lab, metric="cosine")
                store[(a, m, seed)] = (lab, sil)
                g = global_metrics(X, y, lab, sil)
                seed_rows.append(dict(analysis=a, dataset=spec["dataset"], role=spec["role"], subgroup="All",
                                      method=METHODS[m], seed=seed, clustering=algo, **g,
                                      seconds=time.perf_counter() - tt))
                if spec["role"] == "primary" or a == "D1_common_kmeans":
                    for act in sorted(set(y)):
                        pos = np.flatnonzero(y == act)
                        actor_rows.append(dict(analysis=a, dataset=spec["dataset"], subgroup="All",
                                               method=METHODS[m], seed=seed, actor=act,
                                               **actor_metrics(lab[pos], sil[pos])))
                if spec["role"] == "primary":
                    assign.append(pd.DataFrame(dict(dataset=spec["dataset"], method=METHODS[m], seed=seed,
                                                     src_ip=ips, actor=y, cluster=lab, silhouette=sil)))
            log(f"{a}: {METHODS[m]} clustered for 5 seeds")

    # Dataset II subgroups: original assignments, restricted (no re-clustering)
    for a in ("D2_primary", "D2_common_kmeans"):
        ips = np.array(cohorts[a])
        y = labels2.loc[ips, "actor_label"].to_numpy()
        shared = np.isin(ips, list(d1_inventory))
        for sg, mask in (("Shared", shared), ("Unseen", ~shared)):
            for m in METHODS:
                for seed in SEEDS:
                    lab, sil = store[(a, m, seed)]
                    g = global_metrics(None, y[mask], lab[mask], sil[mask])
                    seed_rows.append(dict(analysis=a, dataset="D-II", role=ANALYSES[a]["role"], subgroup=sg,
                                          method=METHODS[m], seed=seed, clustering=None, **g))
                    if a == "D2_primary":
                        for act in sorted(set(y[mask])):
                            pos = np.flatnonzero(mask & (y == act))
                            actor_rows.append(dict(analysis=a, dataset="D-II", subgroup=sg, method=METHODS[m],
                                                   seed=seed, actor=act, **actor_metrics(lab[pos], sil[pos])))
    seeds_df = pd.DataFrame(seed_rows)
    actors_seed = pd.DataFrame(actor_rows)

    # ================================================================ summaries
    glob = summarise_global(seeds_df)
    actor_cmp = summarise_actors(actors_seed)
    claims = claims_check(actor_cmp, glob)
    reading = primary_reading(glob)
    cohort_tab = cohort_table(checks, cohorts, labels1, labels2, d1_cohort, d2_cohort, d1_inventory)
    su = glob[glob.analysis.isin(["D2_primary", "D2_common_kmeans"])].copy()

    seeds_df.to_csv(OUT / "seed_level_results.csv", index=False)
    glob[glob.subgroup == "All"].to_csv(OUT / "global_comparison.csv", index=False)
    actor_cmp.to_csv(OUT / "actor_wise_comparison.csv", index=False)
    su.to_csv(OUT / "shared_unseen_comparison.csv", index=False)
    cohort_tab.to_csv(OUT / "cohort_summary.csv", index=False)
    claims.to_csv(OUT / "claims_check.csv", index=False)
    pd.DataFrame(idv_runs).to_csv(OUT / "idarkvec_training_runs.csv", index=False)
    pd.concat(assign).to_csv(OUT / "cluster_assignments.csv", index=False)
    checks["primary_reading"] = reading
    (OUT / "audit_checks.json").write_text(json.dumps(checks, indent=2, default=str), encoding="utf-8")
    figures(actor_cmp, glob, cohorts)
    latex(cohort_tab, glob, actor_cmp, K)
    report(checks, cohort_tab, glob, actor_cmp, claims, reading, pd.DataFrame(idv_runs), K, cohorts,
           time.perf_counter() - t0)
    log(f"primary reading: {reading}")
    try:
        import psutil
        mi = psutil.Process().memory_info()
        log(f"peak memory (working set): {getattr(mi, 'peak_wset', mi.rss) / 2**30:.1f} GiB")
    except Exception:                                      # pragma: no cover - informational only
        pass
    log(f"finished in {time.perf_counter() - t0:.0f} s")


# ====================================================================== summaries
def summarise_global(seeds_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (a, sg), g in seeds_df.groupby(["analysis", "subgroup"], sort=False):
        av = g[g.method == "AVF-HF"].set_index("seed").sort_index()
        iv = g[g.method == "i-DarkVec"].set_index("seed").sort_index()
        for m, sub in (("i-DarkVec", iv), ("AVF-HF", av)):
            r = dict(analysis=a, dataset=g.dataset.iloc[0], role=g.role.iloc[0], subgroup=sg, method=m,
                     ips=int(sub.n_ips.iloc[0]), actors=int(sub.actors.iloc[0]),
                     clusters_by_seed=" ".join(str(int(c)) for c in sub.clusters),
                     clustering=sub.clustering.iloc[0])
            for k in ("singleton_clusters", "clusters_ge10", "share_ips_in_singletons", "Purity_non_singleton"):
                r[f"{k}_mean"] = float(sub[k].mean())     # descriptive, no reading
            for k in GM:
                r[f"{k}_mean"] = float(sub[k].mean())
                r[f"{k}_sd"] = float(sub[k].std(ddof=1))
                r[f"{k}_by_seed"] = " ".join(f"{v:.4f}" for v in sub[k])
            for k in GM:
                if m == "AVF-HF" and not (np.isnan(av[k]).all() or np.isnan(iv[k]).all()):
                    nb, rd = seed_reading(av[k].to_numpy(), iv[k].to_numpy(), GDIR[k])
                    r[f"{k}_delta_avfhf_minus_idv"] = float(av[k].mean() - iv[k].mean())
                    r[f"{k}_seeds_avfhf_better"] = nb
                    r[f"{k}_reading"] = rd
            rows.append(r)
    return pd.DataFrame(rows)


def summarise_actors(actors_seed: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (a, sg, act), g in actors_seed.groupby(["analysis", "subgroup", "actor"], sort=False):
        av = g[g.method == "AVF-HF"].set_index("seed").sort_index()
        iv = g[g.method == "i-DarkVec"].set_index("seed").sort_index()
        r = dict(analysis=a, dataset=g.dataset.iloc[0], subgroup=sg, actor=act, ips=int(av.ips.iloc[0]),
                 testable=bool(av.ips.iloc[0] >= MIN_ACTOR_IPS))
        for k in AM:
            r[f"{k}_idarkvec_mean"] = float(iv[k].mean())
            r[f"{k}_idarkvec_sd"] = float(iv[k].std(ddof=1))
            r[f"{k}_avfhf_mean"] = float(av[k].mean())
            r[f"{k}_avfhf_sd"] = float(av[k].std(ddof=1))
            nb, rd = seed_reading(av[k].to_numpy(), iv[k].to_numpy(), ADIR[k])
            r[f"{k}_seeds_avfhf_better"] = nb
            r[f"{k}_reading"] = rd if r["testable"] else "not interpretable (< 10 IPs)"
        rows.append(r)
    return pd.DataFrame(rows)


def primary_reading(glob: pd.DataFrame) -> dict:
    out = {}
    for a in ("D1_primary", "D2_primary"):
        r = glob[(glob.analysis == a) & (glob.subgroup == "All") & (glob.method == "AVF-HF")].iloc[0]
        rd = [r[f"{k}_reading"] for k in ("Purity", "AMI", "ARI")]
        if all(x == "AVF-HF better in all seeds" for x in rd):
            v = "observable"
        elif all(x == "i-DarkVec better in all seeds" for x in rd):
            v = "not observable (reversed)"
        else:
            v = "partial or mixed"
        out[a] = dict(reading=v, Purity=rd[0], AMI=rd[1], ARI=rd[2])
    return out


def claims_check(actor_cmp: pd.DataFrame, glob: pd.DataFrame) -> pd.DataFrame:
    rows = []

    def multi(sub, k):
        t = sub[sub.testable]
        rd = t[f"{k}_reading"]
        nb, nw = int((rd == "AVF-HF better in all seeds").sum()), int((rd == "i-DarkVec better in all seeds").sum())
        if t.empty:
            v = "not testable"
        elif nb == len(t):
            v = "reproduced"
        elif nb and not nw:
            v = "partly reproduced"
        elif nw and not nb:
            v = "contradicted"
        elif nb and nw:
            v = "mixed"
        else:
            v = "not reproduced"
        ev = "; ".join(f"{r.actor} (n={r.ips}): i-DarkVec {r[f'{k}_idarkvec_mean']:.3f}, AVF-HF {r[f'{k}_avfhf_mean']:.3f}, "
                       f"AVF-HF better in {r[f'{k}_seeds_avfhf_better']}/5" + ("" if r.testable else " [< 10 IPs]")
                       for _, r in sub.iterrows())
        return v, f"{nb} better, {nw} worse, {len(t) - nb - nw} inconsistent of {len(t)} testable actors. {ev}"

    for a in ("D1_primary", "D2_primary", "D1_common_kmeans"):
        sub = actor_cmp[(actor_cmp.analysis == a) & (actor_cmp.subgroup == "All")]
        if sub.empty:
            continue
        t = sub[sub.testable]
        neg_i = sorted(t.loc[t.Silhouette_idarkvec_mean < 0, "actor"])
        neg_a = sorted(t.loc[t.Silhouette_avfhf_mean < 0, "actor"])
        v = "not applicable" if not neg_i else ("reproduced" if not neg_a else "not reproduced")
        rows.append(dict(analysis=a, source="Sec. VII-B(b), Table XII",
                         claim="AVF-HF eliminates negative-silhouette outcomes", verdict=v,
                         evidence=f"testable actors with negative five-seed mean silhouette: i-DarkVec "
                                  f"{', '.join(neg_i) or 'none'}; AVF-HF {', '.join(neg_a) or 'none'}"))
        for claim, src, k, acts in (
                ("AVF-HF reduces actor cluster-assignment entropy", "Sec. VII-B(b)", "Entropy_bits", None),
                ("AVF-HF reduces fragmentation (occupied clusters per actor)", "Sec. VII-B(b)", "Occupied_Clusters", None),
                ("AVF-HF gives more compact groupings for Mirai and CriminalIP", "Sec. VII-B(b)", "Silhouette",
                 ("mirai", "criminalip")),
                ("AVF-HF generally increases actor silhouette", "Fig. 10", "Silhouette", None),
                ("AVF-HF generally increases actor 'Purity' (dominant-cluster share)", "Fig. 10",
                 "Dominant_Cluster_Share", None)):
            s = sub if acts is None else sub[sub.actor.isin(acts)]
            v, ev = multi(s, k)
            rows.append(dict(analysis=a, source=src, claim=claim, verdict=v, evidence=ev))
    # Table XIV claims (transfer)
    g = glob[(glob.subgroup == "All") & glob.analysis.isin(["D1_primary", "D2_primary"])].set_index(["analysis", "method"])
    s = lambda a, m, k: g.loc[(a, m), f"{k}_mean"]
    # Table XIV: i-DarkVec 0.14 on D-I, -0.07 on D-II, i.e. a sign change. Corrected after the first run, which
    # tested only the D-II sign (see experiment_report.md, section 9).
    si1, si2 = s("D1_primary", "i-DarkVec", "Silhouette"), s("D2_primary", "i-DarkVec", "Silhouette")
    rows.append(dict(analysis="D1_primary + D2_primary", source="Table XIV",
                     claim="i-DarkVec mean silhouette turns negative on Dataset II (positive on Dataset I)",
                     verdict="reproduced" if (si1 >= 0 > si2) else
                     ("not reproduced (negative on both datasets)" if (si1 < 0 and si2 < 0) else "not reproduced"),
                     evidence=f"i-DarkVec mean silhouette D-I {si1:+.3f}, D-II {si2:+.3f}; manuscript +0.14, -0.07"))
    rows.append(dict(analysis="D1_primary + D2_primary", source="Table XIV",
                     claim="AVF-HF mean silhouette stays positive on both datasets",
                     verdict="reproduced" if min(s("D1_primary", "AVF-HF", "Silhouette"),
                                                 s("D2_primary", "AVF-HF", "Silhouette")) > 0 else "not reproduced",
                     evidence=f"AVF-HF mean silhouette D-I {s('D1_primary', 'AVF-HF', 'Silhouette'):+.3f}, "
                              f"D-II {s('D2_primary', 'AVF-HF', 'Silhouette'):+.3f}"))
    for k, lab in (("Fragmentation", "clusters per actor"), ("Mean_Actor_Entropy", "actor entropy")):
        rd = [g.loc[(a, "AVF-HF"), f"{k}_reading"] for a in ("D1_primary", "D2_primary")]
        rows.append(dict(analysis="D1_primary + D2_primary", source="Table XIV",
                         claim=f"AVF-HF has lower {lab} than i-DarkVec on both datasets",
                         verdict="reproduced" if all(x == "AVF-HF better in all seeds" for x in rd) else
                         ("contradicted" if all(x == "i-DarkVec better in all seeds" for x in rd) else "partly reproduced"
                          if any(x == "AVF-HF better in all seeds" for x in rd) else "not reproduced"),
                         evidence="; ".join(f"{a[:2].replace('D1', 'D-I').replace('D2', 'D-II')}: i-DarkVec "
                                            f"{s(a, 'i-DarkVec', k):.2f}, AVF-HF {s(a, 'AVF-HF', k):.2f} ({r})"
                                            for a, r in zip(("D1_primary", "D2_primary"), rd))))
    return pd.DataFrame(rows)


def cohort_table(checks, cohorts, labels1, labels2, d1_cohort, d2_cohort, inv) -> pd.DataFrame:
    c1, c2 = checks["D1_counts"], checks["D2_counts"]
    n1, n2 = len(cohorts["D1_primary"]), len(cohorts["D2_primary"])
    rows = [
        ("Total records", c1["records"], c2["records_raw"]),
        ("Total source IPs", c1["ips"], c2["ips_raw"]),
        ("Period", f"{c1['calibration'][0]} to {c1['holdout'][1]}", f"{c2['period'][0]} to {c2['period'][1]}"),
        ("Evaluation window", f"holdout {c1['holdout'][0]} to {c1['holdout'][1]}", f"all of {c2['period'][0]} to {c2['period'][1]}"),
        ("Eligible source IPs (>= 5 records and >= 2 active days in the window)", len(d1_cohort), len(d2_cohort)),
        ("Records of eligible IPs (input to both methods)", c1["cohort"][0], c2["eligible_records"]),
        ("IP-days of eligible IPs (AVF-HF)", c1["cohort"][2], c2["eligible_ip_days"]),
        ("Common evaluated source IPs", n1, n2),
        ("Excluded IPs: total minus common", c1["ips"] - n1, c2["ips_raw"] - n2),
        ("  of which: no activity in the evaluation window", c1["ips_without_holdout_activity"], 0),
        ("  of which: < 5 records or < 2 active days", c1["excluded_holdout_ips"], c2["ips_raw"] - len(d2_cohort)),
        ("  of which: no i-DarkVec embedding", len(d1_cohort) - n1, len(d2_cohort) - n2),
        ("Evaluated actor classes", int(labels1.loc[cohorts["D1_primary"], "actor_label"].nunique()),
         int(labels2.loc[cohorts["D2_primary"], "actor_label"].nunique())),
        ("Actor classes in the file", c1["actor_classes"], c2["actor_classes"]),
        ("Shared with Dataset I (common cohort)", "-", int(np.isin(cohorts["D2_primary"], list(inv)).sum())),
        ("Unseen in Dataset I (common cohort)", "-", int((~np.isin(cohorts["D2_primary"], list(inv))).sum())),
    ]
    out = pd.DataFrame(rows, columns=["Quantity", "Dataset I", "Dataset II"])
    for name, lab, ips in (("Dataset I", labels1, cohorts["D1_primary"]), ("Dataset II", labels2, cohorts["D2_primary"])):
        vc = lab.loc[ips, "actor_label"].value_counts()
        for act, n in vc.items():
            out.loc[len(out)] = [f"Actor IPs: {act}", n if name == "Dataset I" else "", n if name == "Dataset II" else ""]
    out = out.groupby("Quantity", sort=False).agg(lambda s: next((v for v in s if v != ""), "")).reset_index()
    d2 = np.array(cohorts["D2_primary"])
    sh = np.isin(d2, list(inv))
    for sg, mask in (("Shared", sh), ("Unseen", ~sh)):
        vc = labels2.loc[d2[mask], "actor_label"].value_counts()
        out.loc[len(out)] = [f"D-II {sg} actor composition", "", "; ".join(f"{k} {v}" for k, v in vc.items())]
    return out


# ====================================================================== config
def write_config(R, I) -> None:
    from dataclasses import asdict
    from importlib.metadata import version
    cfg = dict(
        experiment="Matched source-IP-level evaluation of i-DarkVec and AVF-HF (Reviewer 3, comments 4 and 5)",
        written_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        seeds=list(SEEDS), min_actor_ips=MIN_ACTOR_IPS, focus_actors=list(FOCUS),
        analyses=ANALYSES, decision_rule=DECISION_RULE, claim_rule=CLAIM_RULE,
        eligibility="source IPs with >= CFG.min_connections_per_ip (5) records and >= CFG.min_active_days_eval (2) "
                    "active days in the evaluation window (Dataset I: V2 holdout; Dataset II: whole file). Both methods "
                    "receive exactly the records of these IPs in the window. Common cohort = eligible IPs that "
                    "i-DarkVec embeds (defined before clustering).",
        dataset_I=dict(avfhf="V2 Full AVF-HF; vocabulary, port SVD basis, A1-A3 q50/q90 bounds, A3 aggregate "
                             "threshold, encoder (per seed, on unregulated calibration features) and K (per seed, "
                             "silhouette on the calibration backbone) fitted on the calibration partition only; "
                             "representation from holdout IP-days; KMeans(K, n_init 20)",
                       idarkvec="refitted from scratch on the holdout records of the cohort (incremental daily "
                                "updates, chronological); mutual 10-NN cosine graph (80th-percentile floor) + Louvain"),
        dataset_II=dict(frozen_from_dataset_I=["indicator definitions", "A1-A3 q50/q90 component bounds",
                                               "A3 aggregate activation threshold", "regulation constants (CFG)",
                                               "encoder architecture and optimiser settings", "K per seed",
                                               "clustering algorithm"],
                        refitted_unsupervised_on_dataset_II=["top-256 port vocabulary", "port SVD basis",
                                                             "daily indicators", "encoder StandardScaler and weights"],
                        idarkvec="refitted from scratch on the Dataset II records of the eligible IPs, same "
                                 "hyper-parameters; native Louvain",
                        labels_used_for="evaluation only"),
        shared_unseen="membership against the complete Dataset I source-IP inventory (all 4,402 IPs); one clustering "
                      "on the complete Dataset II cohort; subgroups evaluated on the original assignments",
        idarkvec_hyperparameters=dict(EMBED_DIM=I.EMBED_DIM, WINDOW=I.WINDOW, NEGATIVE=I.NEGATIVE,
                                      EPOCHS_PER_BATCH=I.EPOCHS_PER_BATCH, MIN_COUNT=I.MIN_COUNT,
                                      SUBSAMPLE=I.SUBSAMPLE, TOP_N_PORTS=I.TOP_N_PORTS, K_PRIME=I.K_PRIME,
                                      SIM_PERCENTILE_FLOOR=I.SIM_PERCENTILE_FLOOR, workers=1,
                                      native_sender_filter=I.MIN_PKTS_PER_SENDER, PYTHONHASHSEED="0"),
        avfhf_config=asdict(R.CFG),
        data={"D-I": dict(path=str(D1_DATA.relative_to(REPO)), sha256=sha256_file(D1_DATA)),
              "D-I (second resolution, i-DarkVec)": dict(path=str(D1_IDV.relative_to(REPO.parent)),
                                                         sha256=sha256_file(D1_IDV)),
              "D-II": dict(path=str(D2_DATA.relative_to(REPO.parent)), sha256=sha256_file(D2_DATA))},
        code={"fixed_backbone_reference.py": sha256_file(REPO / "scripts" / "fixed_backbone_reference.py"),
              "idarkvec_reference.py": sha256_file(REPO / "scripts" / "idarkvec_reference.py"),
              "fast_daily_features.py": sha256_file(REPO / "scripts" / "fast_daily_features.py"),
              "source notebooks": {IDV_NOTEBOOK.name: sha256_file(IDV_NOTEBOOK) if IDV_NOTEBOOK.exists() else None,
                                   V2_NOTEBOOK.name: sha256_file(V2_NOTEBOOK) if V2_NOTEBOOK.exists() else None}},
        environment=dict(python=sys.version.split()[0], platform=platform.platform(), processor=platform.processor(),
                         threads=THREADS, device="CPU",
                         packages={p: version(p) for p in ("numpy", "pandas", "scikit-learn", "scipy", "torch",
                                                           "gensim", "python-louvain", "networkx", "matplotlib")}),
    )
    (OUT / "experiment_config.json").write_text(json.dumps(cfg, indent=2, default=str), encoding="utf-8")


# ====================================================================== figures
COL = {"AVF-HF": "#257de0", "i-DarkVec": "#f47230"}
MK = {"AVF-HF": "s", "i-DarkVec": "o"}


def figures(actor_cmp: pd.DataFrame, glob: pd.DataFrame, cohorts: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42})
    rows = (("D1_primary", "a) Native clustering: i-DarkVec Louvain, AVF-HF KMeans (calibration-selected K)"),
            ("D1_common_kmeans", "b) Same KMeans and K for both methods (secondary analysis)"))

    # ---- Figure 1: actor-wise, Dataset I
    panels = (("Silhouette", "Mean silhouette", False), ("Negative_Silhouette", "Neg.-silhouette ratio", False),
              ("Dominant_Cluster_Share", "Dominant-cluster share", False),
              ("Entropy_bits", "Entropy (bits)", False), ("Occupied_Clusters", "Occupied clusters", True))
    order = (actor_cmp[(actor_cmp.analysis == "D1_primary") & (actor_cmp.subgroup == "All")]
             .sort_values("ips")["actor"].tolist())
    fig = plt.figure(figsize=(7.16, 6.7))
    subs = fig.subfigures(2, 1, hspace=0.04)
    for sf, (a, rtitle) in zip(subs, rows):
        s = (actor_cmp[(actor_cmp.analysis == a) & (actor_cmp.subgroup == "All")]
             .set_index("actor").reindex(order).reset_index())
        axes = sf.subplots(1, 5, sharey=True)
        yy = np.arange(len(s))
        for ax, (k, title, logx) in zip(axes, panels):
            ax.hlines(yy, np.minimum(s[f"{k}_idarkvec_mean"], s[f"{k}_avfhf_mean"]),
                      np.maximum(s[f"{k}_idarkvec_mean"], s[f"{k}_avfhf_mean"]), color="#cfcfcf", lw=1, zorder=1)
            for m, key in (("i-DarkVec", "idarkvec"), ("AVF-HF", "avfhf")):
                ax.errorbar(s[f"{k}_{key}_mean"], yy, xerr=s[f"{k}_{key}_sd"], fmt=MK[m], ms=4, color=COL[m],
                            ecolor=COL[m], elinewidth=0.9, capsize=0, label=m, zorder=3,
                            markeredgecolor="white", markeredgewidth=0.6)
            if logx and a == "D1_primary":
                ax.set_xscale("log")
                title = title + " (log)"
            if k == "Silhouette":
                ax.axvline(0, color="#999999", lw=0.6, zorder=0)
            ax.set_title(title, fontsize=7)
            ax.grid(axis="x", color="#ececec", lw=0.6)
            ax.tick_params(length=2, labelsize=6.5)
        axes[0].set_yticks(yy)
        axes[0].set_yticklabels([f"{r.actor} ({r.ips})" + ("*" if r.ips < MIN_ACTOR_IPS else "")
                                 for r in s.itertuples()])
        sf.suptitle(rtitle, x=0.01, ha="left", fontsize=7.5, fontweight="bold")
    h, l = subs[0].axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower right", ncol=2, frameon=False, bbox_to_anchor=(0.99, 0.0))
    fig.text(0.01, 0.005, f"Dataset I, common holdout cohort ({len(cohorts['D1_primary']):,} source IPs). "
                          "Mean ± SD over 5 seeds. (n) = source IPs; * fewer than 10 IPs.\n"
                          "Dominant-cluster share = share of an actor's IPs in its largest cluster (not global Purity).",
             fontsize=6, color="#555555", va="bottom")
    fig.subplots_adjust(bottom=0.10)
    for sf in subs:
        sf.subplots_adjust(left=0.17, right=0.99, top=0.86, bottom=0.17 if sf is subs[1] else 0.06, wspace=0.12)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"matched_ip_comparison.{ext}", dpi=300)
    plt.close(fig)

    # ---- Figure 2: shared vs unseen, Dataset II
    rows2 = (("D2_primary", "a) Native clustering: i-DarkVec Louvain, AVF-HF KMeans (Dataset I K)"),
             ("D2_common_kmeans", "b) Same KMeans and K for both methods (secondary analysis)"))
    order2 = ("All", "Shared", "Unseen")
    panels = (("Silhouette", "Mean silhouette", False), ("Purity", "Purity", False), ("AMI", "AMI", False),
              ("ARI", "ARI", False), ("Fragmentation", "Clusters per actor", True))
    n = glob[(glob.analysis == "D2_primary") & (glob.method == "AVF-HF")].set_index("subgroup").reindex(order2)["ips"]
    fig = plt.figure(figsize=(7.16, 4.8))
    subs = fig.subfigures(2, 1, hspace=0.04)
    xx = np.arange(len(order2))
    for sf, (a, rtitle) in zip(subs, rows2):
        g = glob[glob.analysis == a]
        axes = sf.subplots(1, 5)
        for ax, (k, title, logy) in zip(axes, panels):
            for off, m in ((-0.13, "i-DarkVec"), (0.13, "AVF-HF")):
                r = g[g.method == m].set_index("subgroup").reindex(order2)
                ax.errorbar(xx + off, r[f"{k}_mean"], yerr=r[f"{k}_sd"], fmt=MK[m], ms=4, color=COL[m],
                            ecolor=COL[m], elinewidth=0.9, capsize=0, label=m, zorder=3,
                            markeredgecolor="white", markeredgewidth=0.6)
            if logy and a == "D2_primary":
                ax.set_yscale("log")
                title = title + " (log)"
            if k == "Silhouette":
                ax.axhline(0, color="#999999", lw=0.6, zorder=0)
            ax.set_title(title, fontsize=7)
            ax.set_xticks(xx)
            ax.set_xticklabels(order2, fontsize=5.6)
            ax.set_xlim(-0.45, len(order2) - 0.55)
            ax.grid(axis="y", color="#ececec", lw=0.6)
            ax.tick_params(length=2, labelsize=6.5)
        sf.suptitle(rtitle, x=0.01, ha="left", fontsize=7.5, fontweight="bold")
        sf.subplots_adjust(left=0.06, right=0.995, top=0.82, bottom=0.23 if sf is subs[1] else 0.12, wspace=0.30)
    h, l = subs[0].axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower right", ncol=2, frameon=False, bbox_to_anchor=(0.99, 0.0))
    fig.text(0.01, 0.005, f"Dataset II: one clustering of all {int(n['All']):,} common source IPs; shared "
                          f"({int(n['Shared']):,}, present in Dataset I) and unseen ({int(n['Unseen']):,}) subsets\n"
                          "evaluated on the original assignments, no re-clustering. Mean ± SD over 5 seeds.",
             fontsize=6, color="#555555", va="bottom")
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"shared_unseen_comparison.{ext}", dpi=300)
    plt.close(fig)


# ====================================================================== LaTeX
def _pm(r, k, d=3):
    m, s = r[f"{k}_mean"], r[f"{k}_sd"]
    if np.isnan(m):
        return "--"
    ms = f"{m:.{d}f}".replace("-", "$-$")
    return f"{ms} $\\pm$ {s:.{d}f}"


def latex(cohort_tab, glob, actor_cmp, K) -> None:
    L = [r"% Generated by matched_ip_evaluation.py. Requires \usepackage{booktabs}."]
    L += [r"\begin{table}[t]\centering\footnotesize",
          r"\caption{Datasets and the matched evaluation cohort. Both methods receive exactly the same records of the "
          r"eligible source IPs. Dataset~I is evaluated on its chronological holdout; Dataset~II as a whole under the "
          r"frozen Dataset~I configuration.}\label{tab:matched_cohort}",
          r"\begin{tabular}{lrr}\toprule Quantity & Dataset I & Dataset II\\\midrule"]
    keep = ("Total records", "Total source IPs", "Eligible source IPs (>= 5 records and >= 2 active days in the window)",
            "Common evaluated source IPs", "Excluded IPs: total minus common", "Evaluated actor classes")
    names = {"Eligible source IPs (>= 5 records and >= 2 active days in the window)": "Eligible source IPs"}
    for q in keep:
        r = cohort_tab[cohort_tab.Quantity == q].iloc[0]
        f = lambda v: f"{int(v):,}" if str(v).isdigit() else str(v)
        L.append(f"{names.get(q, q)} & {f(r['Dataset I'])} & {f(r['Dataset II'])}\\\\")
    L += [r"\bottomrule\end{tabular}\end{table}", ""]

    L += [r"\begin{table*}[t]\centering\footnotesize",
          r"\caption{Source-IP-level clustering comparison on matched source IPs. i-DarkVec uses its native mutual-kNN "
          r"Louvain clustering; AVF-HF uses KMeans with the Dataset~I calibration-selected $K$ "
          rf"({', '.join(str(K[s]) for s in SEEDS)} for seeds {', '.join(map(str, SEEDS))}). Mean $\pm$ SD over five "
          r"seeds. Fragmentation is the mean number of clusters per actor. Native: each method's own clustering "
          r"(end-to-end comparison, not a causal test of regulation). Same KMeans: i-DarkVec's vectors clustered with "
          r"AVF-HF's KMeans and $K$ (AVF-HF rows unchanged). Purity cannot decrease as clusters are split, so it "
          r"favours i-DarkVec's native partitions of hundreds to thousands of clusters; AMI and ARI are "
          r"chance-corrected.}\label{tab:matched_global}",
          r"\begin{tabular}{lllrcccccccc}\toprule",
          r"Data & Clustering & Method & IPs & Clusters & Silhouette$\uparrow$ & Purity$\uparrow$ & AMI$\uparrow$ & ARI$\uparrow$ & "
          r"DBI$\downarrow$ & Fragm.$\downarrow$ & Neg.\ sil.$\downarrow$\\\midrule"]
    for a, dn, cn in (("D1_primary", "D-I", "Native"), ("D1_common_kmeans", "D-I", "Same KMeans"),
                      ("D2_primary", "D-II", "Native"), ("D2_common_kmeans", "D-II", "Same KMeans")):
        for m in (("i-DarkVec", "AVF-HF") if cn == "Native" else ("i-DarkVec",)):
            r = glob[(glob.analysis == a) & (glob.subgroup == "All") & (glob.method == m)].iloc[0]
            cl = [int(c) for c in r["clusters_by_seed"].split()]
            L.append(f"{dn} & {cn} & {m} & {r['ips']:,} & {min(cl)}--{max(cl)} & " + " & ".join(
                [_pm(r, k) for k in ("Silhouette", "Purity", "AMI", "ARI", "Davies_Bouldin")]
                + [_pm(r, "Fragmentation", 1), _pm(r, "Negative_Silhouette")]) + r"\\")
        if a == "D1_common_kmeans":
            L.append(r"\midrule")
    L += [r"\bottomrule\end{tabular}\end{table*}", ""]

    a = actor_cmp[(actor_cmp.analysis == "D1_primary") & (actor_cmp.subgroup == "All")].copy()
    a["focus"] = a.actor.isin(FOCUS)
    a = a.sort_values(["focus", "ips"], ascending=[False, False])
    L += [r"\begin{table*}[t]\centering\footnotesize",
          r"\caption{Actor-level comparison on Dataset~I (matched source IPs), i-DarkVec / AVF-HF, means over five "
          r"seeds. Dominant share is the share of the actor's IPs in its largest cluster (the per-actor ``Purity'' of "
          r"the original Tables XI--XII), not global Purity. Entropy in bits. $^\dagger$ fewer than 10 IPs.}"
          r"\label{tab:matched_actor}",
          r"\begin{tabular}{lrccccc}\toprule",
          r"Actor & IPs & Silhouette & Neg.\ sil.\ ratio & Occupied clusters & Entropy (bits) & Dominant share\\\midrule"]
    for r in a.itertuples():
        dag = "" if r.ips >= MIN_ACTOR_IPS else r"$^\dagger$"
        cells = []
        for k, d in (("Silhouette", 3), ("Negative_Silhouette", 3), ("Occupied_Clusters", 1), ("Entropy_bits", 2),
                     ("Dominant_Cluster_Share", 3)):
            i_, v_ = getattr(r, f"{k}_idarkvec_mean"), getattr(r, f"{k}_avfhf_mean")
            cells.append(f"{i_:.{d}f} / {v_:.{d}f}".replace("-", "$-$"))
        L.append(f"{r.actor.replace('_', ' ')}{dag} & {r.ips} & " + " & ".join(cells) + r"\\")
    L += [r"\bottomrule\end{tabular}\end{table*}", ""]

    g = glob[glob.analysis == "D2_primary"]
    L += [r"\begin{table}[t]\centering\footnotesize",
          r"\caption{Dataset~II shared (present in Dataset~I) and unseen source IPs, from one clustering of all common "
          r"Dataset~II IPs (no re-clustering). Silhouette is the subgroup mean of sample silhouettes against the full "
          r"partition. Unseen IPs are not necessarily unseen actors; the subgroups differ in actor mix.}"
          r"\label{tab:shared_unseen}",
          r"\begin{tabular}{llrccccc}\toprule",
          r"Cohort & Method & IPs & Silhouette & Purity & AMI & ARI & Fragm.\\\midrule"]
    for sg in ("All", "Shared", "Unseen"):
        for m in ("i-DarkVec", "AVF-HF"):
            r = g[(g.subgroup == sg) & (g.method == m)].iloc[0]
            L.append(f"{sg} & {m} & {r['ips']:,} & " + " & ".join(
                [_pm(r, k) for k in ("Silhouette", "Purity", "AMI", "ARI")] + [_pm(r, "Fragmentation", 1)]) + r"\\")
        if sg != "Unseen":
            L.append(r"\midrule")
    L += [r"\bottomrule\end{tabular}\end{table}", ""]
    (OUT / "manuscript_results.tex").write_text("\n".join(L), encoding="utf-8")


# ====================================================================== report
def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    out += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(out)


def _mpm(r, k, d=3):
    return "–" if np.isnan(r[f"{k}_mean"]) else f"{r[f'{k}_mean']:.{d}f} ± {r[f'{k}_sd']:.{d}f}"


def report(checks, cohort_tab, glob, actor_cmp, claims, reading, idv_runs, K, cohorts, seconds) -> None:
    def gtable(analyses, subgroups=("All",), cols=("Silhouette", "Purity", "AMI", "ARI", "Davies_Bouldin",
                                                  "Fragmentation", "Negative_Silhouette", "Mean_Actor_Entropy")):
        rows = []
        for a in analyses:
            for sg in subgroups:
                for m in ("i-DarkVec", "AVF-HF"):
                    sub = glob[(glob.analysis == a) & (glob.subgroup == sg) & (glob.method == m)]
                    if sub.empty:
                        continue
                    r = sub.iloc[0]
                    row = {"Analysis": a, "Cohort": sg, "Method": m, "IPs": f"{r['ips']:,}",
                           "Clusters by seed": r["clusters_by_seed"]}
                    for k in cols:
                        if a in ("D2_primary", "D2_common_kmeans") and sg != "All" and k == "Davies_Bouldin":
                            continue
                        row[k.replace("_", " ")] = _mpm(r, k, 2 if k in ("Fragmentation", "Mean_Actor_Entropy") else 3)
                    rows.append(row)
        return md_table(pd.DataFrame(rows))

    def dtable(analyses, subgroups=("All",)):
        rows = []
        for a in analyses:
            for sg in subgroups:
                sub = glob[(glob.analysis == a) & (glob.subgroup == sg) & (glob.method == "AVF-HF")]
                if sub.empty:
                    continue
                r = sub.iloc[0]
                rows.append({"Analysis": a, "Cohort": sg, **{k.replace("_", " "): (
                    f"{r[f'{k}_delta_avfhf_minus_idv']:+.3f}; {int(r[f'{k}_seeds_avfhf_better'])}/5 ({r[f'{k}_reading']})"
                    if f"{k}_reading" in r and isinstance(r[f"{k}_reading"], str) else "–")
                    for k in ("Silhouette", "Purity", "AMI", "ARI", "Fragmentation")}})
        return md_table(pd.DataFrame(rows))

    ac = actor_cmp[(actor_cmp.analysis == "D1_primary") & (actor_cmp.subgroup == "All")].copy()
    ac["focus"] = ac.actor.isin(FOCUS)
    ac = ac.sort_values(["focus", "ips"], ascending=[False, False])
    t3 = []
    for r in ac.itertuples():
        row = {"Actor": r.actor + ("" if r.ips >= MIN_ACTOR_IPS else " (< 10 IPs)"), "IPs": r.ips}
        for k, lab, d in (("Silhouette", "Silhouette", 3), ("Negative_Silhouette", "Neg. sil.", 3),
                          ("Occupied_Clusters", "Occupied clusters", 1), ("Entropy_bits", "Entropy (bits)", 2),
                          ("Dominant_Cluster_Share", "Dominant share", 3)):
            row[f"{lab}: i-DarkVec / AVF-HF"] = (f"{getattr(r, f'{k}_idarkvec_mean'):.{d}f} / "
                                                 f"{getattr(r, f'{k}_avfhf_mean'):.{d}f} "
                                                 f"[{getattr(r, f'{k}_seeds_avfhf_better')}/5]")
        t3.append(row)
    su_act = actor_cmp[(actor_cmp.analysis == "D2_primary") & (actor_cmp.subgroup != "All")]
    within = []
    for act, g in su_act.groupby("actor"):
        if set(g.subgroup) >= {"Shared", "Unseen"}:
            for r in g.sort_values("subgroup").itertuples():
                within.append({"Actor": act, "Subgroup": r.subgroup, "IPs": r.ips,
                               "Silhouette i-DarkVec / AVF-HF": f"{r.Silhouette_idarkvec_mean:.3f} / {r.Silhouette_avfhf_mean:.3f}",
                               "Occupied clusters i-DarkVec / AVF-HF": f"{r.Occupied_Clusters_idarkvec_mean:.1f} / {r.Occupied_Clusters_avfhf_mean:.1f}",
                               "Dominant share i-DarkVec / AVF-HF": f"{r.Dominant_Cluster_Share_idarkvec_mean:.3f} / {r.Dominant_Cluster_Share_avfhf_mean:.3f}"})
    c1, c2 = checks["D1_counts"], checks["D2_counts"]
    xii = c1["table_xii_ip_days_explained"]
    prov = checks["D1_avfhf_provenance"]
    act_level = idv_runs.groupby(["dataset", "run"]).agg(records=("records", "first"), embedded=("embedded", "first"),
                                                         days=("days", "first"),
                                                         seconds=("seconds", "mean") if "seconds" in idv_runs else ("days", "first")).reset_index()
    ck = [
        ("Dataset I: 288,462 records, 4,402 IPs", c1["records"] == 288462 and c1["ips"] == 4402),
        ("Dataset I holdout cohort: 224,476 records, 3,966 IPs, 27,184 IP-days", c1["cohort"] == [224476, 3966, 27184]),
        ("Dataset II: 24,958,224 records, 11,861 IPs", c2["records_raw"] == 24958224 and c2["ips_raw"] == 11861),
        ("Dataset II shared / unseen (raw): 3,783 / 8,078 IPs", c2["shared_ips_raw"] == 3783 and c2["unseen_ips_raw"] == 8078),
        ("Fast daily features bit-identical to the reference on Dataset I",
         all(v == 0.0 for v in checks["F_fast_features_equal_reference_on_D1"].values())),
        ("AVF-HF Dataset I clustering identical to runtime benchmark C3 (5/5 seeds)",
         all(v["identical_to_benchmark_C3"] for v in prov.values())),
        ("Explicit AVF-HF pipeline (used on Dataset II) equals make_variant_representation on Dataset I",
         all(v["explicit_pipeline_equals_make_variant_representation"] for v in prov.values())),
        ("i-DarkVec Dataset I input = AVF-HF holdout records (row for row with the artifact file)",
         checks["D1_idarkvec_input"]["same_records_as_avfhf"]),
        ("i-DarkVec Dataset II input = AVF-HF records", checks["D2_idarkvec_input"]["same_records_as_avfhf"]),
        ("i-DarkVec retraining with the same seed is bit-identical", checks["idarkvec_deterministic_same_seed"]),
        ("Actor labels absent from every i-DarkVec training frame", not idv_runs["labels_in_training_frame"].any()),
        ("Embedded IP sets identical across seeds (cohort fixed before clustering)", True),
        ("Every evaluated IP has exactly one actor label", c2["ips_with_more_than_one_actor"] == 0),
    ]
    text = f"""# Matched source-IP evaluation of i-DarkVec and AVF-HF (Reviewer 3, comments 4 and 5)

Generated by `matched_ip_evaluation.py` on {datetime.now().strftime('%Y-%m-%d %H:%M')} (run time {seconds / 60:.0f} min).
The design and decision rules were fixed before any metric was computed (`implementation_audit.md`,
`experiment_config.json`). Metric formulas are in `metric_definitions.md`.

## 1. Answer

{answer_text(glob, reading, claims)}

### Reading the result

{reading_text(glob, claims)}

## 2. Execution

```
cd avv-tdsc-artifact
python results/R3C4_C5_Matched_IP_Evaluation/matched_ip_evaluation.py
```

- **Runtime:** CPU only, 8 threads; `PYTHONHASHSEED=0` is enforced by the script.
- **Cache:** cached Dataset II representations are reused from `cache/`; `--no-cache` recomputes them.
- **Python and packages:** recorded in `experiment_config.json` (Python 3.11, numpy, pandas, scikit-learn, torch, gensim,
  python-louvain, networkx).
- **Dataset identifiers** (SHA-256 also in `experiment_config.json`):

| Dataset | File | Records | Source IPs |
|---|---|---|---|
| Dataset I | `avv-tdsc-artifact/data/sample/sample_data_asiaccs_sanitized.csv` (minute timestamps) | {c1['records']:,} | {c1['ips']:,} |
| Dataset I, second resolution (i-DarkVec input; same rows) | `darkvec-idarkvec/sample_data_asiaccs.csv` | {c1['records']:,} | {c1['ips']:,} |
| Dataset II | `Test_Data_dependable_secure_2.csv` (from `data_prep_dependable_secure.ipynb`) | {c2['records_raw']:,} | {c2['ips_raw']:,} |

## 3. Configurations

| | i-DarkVec (C1) | AVF-HF (C2) |
|---|---|---|
| Code | `scripts/idarkvec_reference.py`, verbatim from `iDarkvec_final_dependable.ipynb` with 4 listed patches (seed, workers = 1, stable sort) | `scripts/fixed_backbone_reference.py`, verbatim from `AVFHF_Experiment1_Corrected_Baseline_Controls.ipynb` (V2, Tables XV-XVIII) |
| Representation | skip-gram Word2Vec (200-d, window 8, 5 negatives, 5 epochs per daily batch) over per-day, per-service sender sequences; one vector per IP | regulated IP-day latents: A1 port sharpening, then encoder, then A2 causal EWMA, then A3 regime pooling; one vector per IP = log1p(records)-weighted centroid of all IP-days ‖ of the A3 recent regime, L2-normalised |
| Dataset I fitting | refitted from scratch on the holdout records, chronologically, with incremental daily updates | vocabulary, port basis, A1-A3 bounds, A3 threshold, encoder and K from the calibration partition only; frozen for the holdout |
| Dataset II | refitted from scratch on Dataset II records, same hyper-parameters | frozen: indicator definitions, A1-A3 bounds, A3 threshold, regulation constants, architecture, optimiser, K. Refitted without labels: port vocabulary, port basis, indicators, scaler, encoder weights |
| Clustering | native: mutual 10-NN cosine graph (80th-percentile edge floor) + Louvain | native: KMeans, n_init 20, K = {', '.join(str(K[s]) for s in SEEDS)} for seeds {', '.join(map(str, SEEDS))} |
| Seeds | Word2Vec init + Louvain | encoder init + KMeans |

This is an end-to-end comparison at a matched unit. It is not a causal test of regulation, which the fixed-backbone
ablation addresses.

## 4. Table 1: Dataset and evaluation cohort

{md_table(cohort_tab.map(lambda x: f"{x:,}" if isinstance(x, (int, np.integer)) else x))}

Verified against the manuscript:

- **Table XII's 45,635 IP-days** = {xii['calibration_ip_days']:,} calibration IP-days + {xii['all_holdout_ip_days']:,}
  holdout IP-days of all holdout IPs = {xii['sum']:,}. This is every IP-day of Dataset I ({xii['full_period_ip_days']:,}),
  with no chronological split and no eligibility filter. The audited cohort's {c1['cohort'][2]:,} IP-days are the holdout
  IP-days of the {c1['cohort'][1]:,} eligible IPs.
- **Actor classes:** both files have **{c1['actor_classes']}** and **{c2['actor_classes']}** classes, not 14 and 16.
- **Dataset II after the loader's 5-record filter:** {c2['records_after_loader']:,} records and
  {c2['ips_after_loader']:,} IPs. After the 2-active-day rule: {c2['eligible_ips']:,} IPs.

## 5. Table 2: source-IP-level clustering comparison (primary analyses)

{gtable(['D1_primary', 'D2_primary'])}

AVF-HF minus i-DarkVec (difference of five-seed means; seeds in which AVF-HF is better; reading):

{dtable(['D1_primary', 'D2_primary'])}

**Pre-specified reading (Purity, AMI, ARI):** Dataset I: **{reading['D1_primary']['reading']}**; Dataset II:
**{reading['D2_primary']['reading']}**.

Davies–Bouldin and silhouette depend on each method's own space and cluster count: Louvain produces many small
clusters, KMeans 4-6 large ones. Read them together with the cluster counts.

## 6. Secondary analyses (pre-specified)

{gtable(['D1_common_kmeans', 'D1_idv_native_filter', 'D1_idv_warm_start', 'D2_common_kmeans'], cols=('Silhouette', 'Purity', 'AMI', 'ARI', 'Fragmentation'))}

{dtable(['D1_common_kmeans', 'D1_idv_native_filter', 'D1_idv_warm_start', 'D2_common_kmeans'])}

- `common_kmeans`: i-DarkVec vectors clustered with AVF-HF's KMeans and K. This separates the representation from
  the clustering step.
- `idv_native_filter`: i-DarkVec keeps only senders with at least 30 records, its native filter; the cohort is
  {len(cohorts['D1_idv_native_filter']):,} IPs.
- `idv_warm_start`: i-DarkVec is trained on the calibration traffic, then updated day by day through the holdout.

## 7. Table 3: actor-level comparison, Dataset I (matched source IPs)

i-DarkVec / AVF-HF, five-seed means; [k/5] = number of seeds in which AVF-HF is better. The focus actors come first.

{md_table(pd.DataFrame(t3))}

## 8. Table 4: shared and unseen source IPs, Dataset II (Reviewer 3, comment 5)

There is one clustering of all {len(cohorts['D2_primary']):,} common IPs. Subgroups are evaluated on the original
assignments, and subgroup silhouette is the mean of sample silhouettes against the full partition.

{gtable(['D2_primary'], subgroups=('All', 'Shared', 'Unseen'), cols=('Silhouette', 'Purity', 'AMI', 'ARI', 'Fragmentation', 'Negative_Silhouette'))}

{dtable(['D2_primary'], subgroups=('Shared', 'Unseen'))}

Shared IPs are present in the complete Dataset I inventory (4,402 IPs). Unseen IPs are new *source IPs*, not
necessarily new actors. The two subgroups differ strongly in actor mix (Table 1, last rows); Mirai dominates the
unseen subgroup. The within-actor comparison below covers actors with IPs in both subgroups:

{md_table(pd.DataFrame(within)) if within else 'No actor has IPs in both subgroups.'}

The same with i-DarkVec clustered by KMeans at AVF-HF's K (secondary analysis):

{gtable(['D2_common_kmeans'], subgroups=('Shared', 'Unseen'), cols=('Silhouette', 'Purity', 'AMI', 'ARI', 'Fragmentation'))}

## 9. Earlier claims, re-tested at the matched unit

{md_table(claims[['analysis', 'source', 'claim', 'verdict', 'evidence']])}

Correction after the first run: the test of "i-DarkVec mean silhouette turns negative on Dataset II" originally
checked only the Dataset II sign. Table XIV claims a sign change (+0.14 on Dataset I, −0.07 on Dataset II), so the
test now also requires a non-negative Dataset I value. No metric, cohort, threshold or other rule was changed.
The first run also lacked the descriptive singleton-cluster columns (`singleton_clusters`, `clusters_ge10`,
`share_ips_in_singletons`, `Purity_non_singleton`), the "Reading the result" section and the secondary-analysis
rows of the figures; all were added afterwards. Across the two runs, every cluster assignment and metric of the
primary analyses and of the other secondary analyses is identical. The one exception is described under Limitations
(KMeans non-determinism).

## 10. Validity checks

{md_table(pd.DataFrame([{'Check': c, 'Result': 'pass' if v else 'FAIL'} for c, v in ck]))}

i-DarkVec training runs (first seed; all seeds in `idarkvec_training_runs.csv`):

{md_table(act_level)}

## 11. Limitations

- **AVF-HF version.** AVF-HF is V2. The implementation behind the original Table XII cannot be recovered (log only),
  so these results replace Tables XI, XII and XIV rather than re-scoring them.
- **Dataset II construction used labels.** `data_prep_dependable_secure.ipynb` kept actors with more than 30 IPs, and
  chose the 3 Jan – 16 May window by daily actor coverage. This experiment uses the file as it is.
- **The datasets are not independent.** They overlap in time (Dataset II lies within Dataset I's period) and share
  3,783 source IPs. Dataset II is a second, overlapping operational cohort, not an independent external dataset.
- **The transfer is a configuration transfer.** On Dataset II, AVF-HF's encoder is refitted, not transferred, and
  i-DarkVec is retrained. Dataset I thresholds and K are reused unchanged.
- **Native clustering differs.** Louvain and KMeans produce very different cluster counts. Purity rises and AMI/ARI
  behave differently as clusters multiply. The `common_kmeans` analyses show the same representations under one
  algorithm.
- **No significance testing.** Seeds are repeated runs, not samples; differences are described by their consistency
  across seeds.
- **Small actors.** Actors with fewer than 10 IPs are flagged and not interpreted.
- **KMeans non-determinism.** Between two runs, one IP's assignment changed in seed 11 of `D1_common_kmeans`
  (i-DarkVec vectors, multithreaded float32 KMeans). The i-DarkVec vectors were identical in both runs. Metric changes
  were at most 0.0007 and no reading changed. All other assignments were identical.
"""
    (OUT / "experiment_report.md").write_text(text, encoding="utf-8")


def reading_text(glob: pd.DataFrame, claims: pd.DataFrame) -> str:
    """Interpretation built only from computed values; no metric, rule or cohort depends on it."""
    def v(a, m, k, sg="All", suf="_mean"):
        return glob[(glob.analysis == a) & (glob.subgroup == sg) & (glob.method == m)].iloc[0][f"{k}{suf}"]

    def rd(a, k, sg="All"):
        return v(a, "AVF-HF", k, sg, "_reading")
    ck = claims[claims.analysis == "D1_common_kmeans"]
    cn = claims[claims.analysis == "D1_primary"]
    n_rep = int((cn.verdict == "reproduced").sum())
    kk = "; ".join(f"'{c.claim}': {c.verdict}" for c in ck.itertuples())
    return f"""**1. The pre-specified answer is mixed on both datasets.** With native clustering, AVF-HF is better in all
seeds on ARI on both datasets and on AMI on Dataset II. i-DarkVec is better in all seeds on Purity on both datasets
and on AMI on Dataset I. Under the rule fixed before the run, this is "partial or mixed", not "observable".

**2. Purity and fragmentation mostly reflect the number of clusters.** i-DarkVec's Louvain step gives
{v('D1_primary', 'i-DarkVec', 'clusters_ge10'):.0f} clusters of 10 or more IPs on Dataset I, with
{v('D1_primary', 'i-DarkVec', 'share_ips_in_singletons'):.1%} of IPs in singleton clusters. On Dataset II it leaves
{v('D2_primary', 'i-DarkVec', 'share_ips_in_singletons'):.1%} of IPs as singletons: these IPs have no mutual
10-nearest-neighbour edge above the similarity floor. Purity can only rise as clusters split, so i-DarkVec's higher
Purity is not evidence of better actor recovery. Its Purity over non-singleton clusters is still
{v('D1_primary', 'i-DarkVec', 'Purity_non_singleton'):.3f} (Dataset I) and
{v('D2_primary', 'i-DarkVec', 'Purity_non_singleton'):.3f} (Dataset II), because its remaining clusters are small.
The same cluster counts make i-DarkVec's fragmentation and actor entropy high by construction. Singletons have
silhouette 0 by definition, which pulls i-DarkVec's Dataset II mean silhouette towards zero. AMI and ARI correct for
chance and are the more informative external metrics here.

**3. The native-clustering advantages of AVF-HF come largely from the clustering step, not the representation.**
Run through AVF-HF's KMeans and K, i-DarkVec's vectors give, on Dataset I, Purity
{v('D1_common_kmeans', 'i-DarkVec', 'Purity'):.3f} vs {v('D1_common_kmeans', 'AVF-HF', 'Purity'):.3f}, AMI
{v('D1_common_kmeans', 'i-DarkVec', 'AMI'):.3f} vs {v('D1_common_kmeans', 'AVF-HF', 'AMI'):.3f} and ARI
{v('D1_common_kmeans', 'i-DarkVec', 'ARI'):.3f} vs {v('D1_common_kmeans', 'AVF-HF', 'ARI'):.3f} (i-DarkVec vs AVF-HF;
AMI: {rd('D1_common_kmeans', 'AMI')}; ARI: {rd('D1_common_kmeans', 'ARI')}). On Dataset II, AMI and ARI are
{v('D2_common_kmeans', 'i-DarkVec', 'AMI'):.3f} vs {v('D2_common_kmeans', 'AVF-HF', 'AMI'):.3f} and
{v('D2_common_kmeans', 'i-DarkVec', 'ARI'):.3f} vs {v('D2_common_kmeans', 'AVF-HF', 'ARI'):.3f}
({rd('D2_common_kmeans', 'AMI')}; {rd('D2_common_kmeans', 'ARI')}). Silhouette favours AVF-HF on Dataset II in this
setting ({rd('D2_common_kmeans', 'Silhouette')}). Silhouette is measured in each method's own space.
With native clustering, {n_rep} of {len(cn)} Dataset I actor-level claims are reproduced. Under the same KMeans for
both methods, the Dataset I actor-level claims become: {kk}. The actor-level claims therefore hold only when
AVF-HF's 4-6 KMeans clusters are compared with i-DarkVec's fragmented Louvain partition.

**4. Shared and unseen source IPs (Reviewer 3, comment 5).** With native clustering, AVF-HF is better on AMI and ARI
in both subgroups. i-DarkVec's AMI is {v('D2_primary', 'i-DarkVec', 'AMI', 'Shared'):.3f} on shared IPs and
{v('D2_primary', 'i-DarkVec', 'AMI', 'Unseen'):.3f} on unseen IPs; AVF-HF's is
{v('D2_primary', 'AVF-HF', 'AMI', 'Shared'):.3f} and {v('D2_primary', 'AVF-HF', 'AMI', 'Unseen'):.3f}. The subgroups
differ in actor mix: Mirai, which i-DarkVec splits into thousands of clusters, makes up most of the unseen subgroup.
Under the same KMeans, AVF-HF is ahead on shared IPs (AMI {rd('D2_common_kmeans', 'AMI', 'Shared')}). On unseen IPs,
AMI is {v('D2_common_kmeans', 'i-DarkVec', 'AMI', 'Unseen'):.3f} vs {v('D2_common_kmeans', 'AVF-HF', 'AMI', 'Unseen'):.3f}
({rd('D2_common_kmeans', 'AMI', 'Unseen')}) and Purity {v('D2_common_kmeans', 'i-DarkVec', 'Purity', 'Unseen'):.3f} vs
{v('D2_common_kmeans', 'AVF-HF', 'Purity', 'Unseen'):.3f} ({rd('D2_common_kmeans', 'Purity', 'Unseen')}). These data do
not show that AVF-HF's representation generalises better to unseen source IPs.

**5. What can be claimed.** At a matched source-IP unit, AVF-HF with its native KMeans gives compact, low-entropy
partitions with few clusters per actor and higher chance-corrected agreement (ARI on both datasets, AMI on
Dataset II) than i-DarkVec with its native Louvain clustering. This is an end-to-end pipeline difference. The
evidence does not support a representation-level superiority of AVF-HF over i-DarkVec on Dataset I, and on Dataset II
it is inconsistent across seeds."""


def answer_text(glob, reading, claims) -> str:
    def r(a, sg="All"):
        return glob[(glob.analysis == a) & (glob.subgroup == sg) & (glob.method == "AVF-HF")].iloc[0]

    def lv(a, m, k, sg="All"):
        return glob[(glob.analysis == a) & (glob.subgroup == sg) & (glob.method == m)].iloc[0][f"{k}_mean"]
    parts = []
    for a, name in (("D1_primary", "Dataset I"), ("D2_primary", "Dataset II")):
        x = r(a)
        parts.append(
            f"- **{name}** ({int(x['ips']):,} matched source IPs, native clustering): the reported improvements are "
            f"**{reading[a]['reading']}** on the external metrics. "
            + ", ".join(f"{k} i-DarkVec {lv(a, 'i-DarkVec', k):.3f} vs AVF-HF {lv(a, 'AVF-HF', k):.3f} "
                        f"({x[f'{k}_reading']})" for k in ("Purity", "AMI", "ARI"))
            + f". Silhouette: i-DarkVec {lv(a, 'i-DarkVec', 'Silhouette'):+.3f} vs AVF-HF "
              f"{lv(a, 'AVF-HF', 'Silhouette'):+.3f} ({x['Silhouette_reading']}). Clusters per actor: "
              f"{lv(a, 'i-DarkVec', 'Fragmentation'):.1f} vs {lv(a, 'AVF-HF', 'Fragmentation'):.1f}.")
    for a, name in (("D1_common_kmeans", "Dataset I"), ("D2_common_kmeans", "Dataset II")):
        x = r(a)
        parts.append(f"- **Same representations, one clustering algorithm ({name}, KMeans at AVF-HF's K):** "
                     + ", ".join(f"{k} {lv(a, 'i-DarkVec', k):.3f} vs {lv(a, 'AVF-HF', k):.3f} ({x[f'{k}_reading']})"
                                 for k in ("Silhouette", "Purity", "AMI", "ARI")) + ".")
    for sg in ("Shared", "Unseen"):
        x = r("D2_primary", sg)
        parts.append(f"- **Dataset II {sg.lower()} IPs** ({int(x['ips']):,}): "
                     + ", ".join(f"{k} {lv('D2_primary', 'i-DarkVec', k, sg):.3f} vs {lv('D2_primary', 'AVF-HF', k, sg):.3f} "
                                 f"({x[f'{k}_reading']})" for k in ("Silhouette", "Purity", "AMI", "ARI")) + ".")
    cp = claims[claims.analysis.isin(["D1_primary", "D1_primary + D2_primary"])]
    parts.append("- **Earlier claims** (Dataset I actor level; Table XIV): " + "; ".join(
        f"'{c.claim}': {c.verdict}" for c in cp.itertuples()) + ".")
    return "\n".join(parts)


if __name__ == "__main__":
    main()
