"""Robustness checks for the matched comparison of V2 AVF-HF (Algorithm 1) and i-DarkVec.

Extends results/R3C4_C5_Matched_IP_Evaluation, which it reads but never writes:
  item 2  evaluation unit       source IP (both datasets) and IP-day (Dataset I)
  item 3  reference partitions  one-cluster partition and size-matched random partitions
  item 4  cluster count         KMeans on both representations at a fixed grid of k
  item 5  data uncertainty      actor-stratified bootstrap over source IPs, 95% CIs of the differences

The representations are produced by the same code, inputs, seeds and settings as R3C4_C5. Neither method,
no threshold, no regulation constant and no cohort is changed. Every design choice and decision rule is written to
results/config.json before the first metric is computed. Actor labels are used for evaluation only.

Run from the repository root:  python experiments/v2_matched_robustness/run_robustness.py
"""
from __future__ import annotations

import os
import subprocess
import sys

if os.environ.get("PYTHONHASHSEED") != "0":            # gensim seeds word vectors from Python's string hash
    os.environ["PYTHONHASHSEED"] = "0"
    sys.exit(subprocess.call([sys.executable, *sys.argv], env=os.environ.copy()))

THREADS = 8
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = str(THREADS)
os.environ.setdefault("MPLBACKEND", "Agg")

import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
R3 = REPO / "results" / "R3C4_C5_Matched_IP_Evaluation"
OUT = HERE / "results"
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(R3))
import matched_ip_evaluation as M                       # helpers, paths and seeds only; its main() is not run

# ---------------------------------------------------------------- design (fixed before any metric is computed)
SEEDS = tuple(M.SEEDS)
K_GRID = (5, 10, 20, 50, 100, 200)
SWEEP_N_INIT_IP = 10
SWEEP_N_INIT_IPDAY = 3
N_PERM = 200
B_NATIVE = 1000
B_SWEEP = 200
B_IPDAY = 200
SIL_SAMPLE_IPDAY = 5000
MIN_ACTOR_IPS = 10
BOOT_METRICS = ("AMI", "ARI", "Purity", "Macro_Dominant_Share", "Macro_Entropy_bits")
DIRECTION = dict(AMI=1, ARI=1, Purity=1, Macro_Dominant_Share=1, Macro_Entropy_bits=-1)
RNG_SEED = 20261218
if "--smoke" in sys.argv:                                 # code check only; never used for results
    SEEDS, K_GRID, N_PERM, B_NATIVE, B_SWEEP, B_IPDAY = SEEDS[:2], (5, 20), 5, 8, 8, 8
    OUT = HERE / "results_smoke"

DESIGN = dict(
    purpose="Robustness of the matched V2 AVF-HF vs i-DarkVec comparison (Reviewer 3, comments 4-5): evaluation unit, "
            "reference partitions, cluster count, data uncertainty. Not a change to either method.",
    avfhf="V2 AVF-HF (scripts/fixed_backbone_reference.py), i.e. Algorithm 1 of the manuscript: per-(date, IP) "
          "features, A1-A3 thresholds and K calibrated on the Dataset I calibration partition, regulation, "
          "autoencoder, KMeans. Identical code path and settings to R3C4_C5.",
    idarkvec="scripts/idarkvec_reference.py (verbatim notebook extraction): incremental daily Word2Vec, mutual "
             "10-NN graph, Louvain. Identical code path and settings to R3C4_C5.",
    seeds=list(SEEDS),
    datasets=dict(
        D1="Dataset I chronological holdout, common cohort of R3C4_C5 (D1_primary). Representations recomputed.",
        D2="Dataset II eligible cohort of R3C4_C5 (D2_primary). Representations read from the R3C4_C5 cache; "
           "validated by reproducing its stored native cluster assignments exactly."),
    units=dict(
        IP="one vector per source IP: AVF-HF A3-aware pooling (native), i-DarkVec final embedding (native)",
        IP_day="Dataset I only. AVF-HF: IP-day latent after A1 regulation and A2 smoothing (the representation "
               "before pooling; A3 acts in pooling and is therefore not applied). i-DarkVec: the IP's vector at "
               "the end of each day on which the IP is active, from the same incremental training run. Common "
               "set = IP-days with both vectors. Dataset II is excluded for compute reasons (about 6 min of "
               "i-DarkVec retraining per seed and KMeans on about 10^5 IP-days per k).",
    ),
    partitions=dict(
        native="AVF-HF: KMeans at its calibration-selected K (n_init 20). i-DarkVec: Louvain. IP unit only "
               "(neither method natively clusters IP-days).",
        kmeans_grid=f"KMeans on L2-normalised vectors of both methods at k in {list(K_GRID)} "
                    f"(n_init {SWEEP_N_INIT_IP} for IPs, {SWEEP_N_INIT_IPDAY} for IP-days, random_state = seed)",
    ),
    reference_partitions=dict(
        one_cluster="all items in one cluster: Purity = largest actor share, dominant share 1, entropy 0, "
                    "AMI 0, ARI 0",
        size_matched_random=f"{N_PERM} random permutations of each observed partition's labels (same cluster "
                            "sizes); excess = observed - mean over permutations",
    ),
    bootstrap=dict(
        scheme="source IPs resampled with replacement within each actor (IP-day unit: all days of each "
               "resampled IP); the same resample is applied to both methods and all seeds; the statistic is "
               "the seed-mean of AVF-HF minus the seed-mean of i-DarkVec; percentile 95% CI",
        replicates=dict(native=B_NATIVE, kmeans_grid_IP=B_SWEEP, kmeans_grid_IP_day=B_IPDAY),
        metrics=list(BOOT_METRICS),
    ),
    bootstrap_correction=dict(
        added="2026-12-18, after the first full run and before its results were computed",
        reason="in the first run some percentile intervals excluded the full-sample estimate. Resampling with "
               "replacement duplicates IPs, and a duplicated IP always shares its own cluster, which inflates "
               "agreement for partitions with many small clusters (i-DarkVec's Louvain partitions). The "
               "pre-registered bootstrap results are kept and reported.",
        scheme="stratified half-sampling without replacement: in each replicate, floor(n_a/2) IPs (at least 1) "
               "are drawn without replacement from each actor a (IP-day unit: all days of the drawn IPs); the same "
               "subsample is used for both methods and all seeds. With m = n/2 the variance of a half-sample "
               "statistic about the full-sample value approximates the variance of the full-sample statistic "
               "(factor m/(n-m) = 1). CI = full-sample difference + 2.5th and 97.5th percentiles of (half-sample "
               "difference - mean half-sample difference). Same replicate counts and decision rule.",
        used_for="interpretation; the pre-registered bootstrap readings are reported alongside",
    ),
    metrics=dict(
        Purity="sum over clusters of the largest actor count / n",
        AMI="adjusted mutual information (sklearn, arithmetic)", ARI="adjusted Rand index",
        Macro_Dominant_Share=f"mean over actors with >= {MIN_ACTOR_IPS} IPs of the share of the actor's items in "
                             "its largest cluster",
        Macro_Entropy_bits=f"mean over the same actors of the entropy (bits) of the actor's cluster distribution",
        Macro_Fragmentation="mean over the same actors of the number of clusters occupied",
        Largest_Cluster_Share="share of items in the largest cluster",
        Effective_Clusters="exp(entropy in nats of the cluster-size distribution)",
        Silhouette="cosine, on L2-normalised vectors; IP-day unit on a fixed random sample of "
                   f"{SIL_SAMPLE_IPDAY} IP-days shared by both methods; descriptive only",
    ),
    decision_rules=dict(
        difference="for a metric and partition: 'AVF-HF better' if the 95% CI of the oriented difference lies "
                   "entirely on AVF-HF's side of 0, 'i-DarkVec better' if entirely on i-DarkVec's side, otherwise "
                   "'no supported difference'",
        headline="per dataset and unit, native partitions (IP unit) from AMI and ARI: both 'AVF-HF better' -> "
                 "'AVF-HF better'; both 'i-DarkVec better' -> 'i-DarkVec better'; otherwise 'mixed or no "
                 "supported difference'",
        k_grid="for AMI and ARI, the number of k values at which each method is better; 'AVF-HF better across k' "
               "only if AVF-HF is better at every k on both, likewise for i-DarkVec, otherwise 'depends on k'",
        actor_metrics="dominant share, entropy and fragmentation are interpreted only as excess over the "
                      "size-matched random partition; they do not enter the headline",
        no_tuning="no setting is changed after results are seen; all analyses are reported",
    ),
)


def log(msg: str) -> None:
    line = f"[{datetime.now().isoformat(timespec='seconds')}] {msg}"
    print(line, flush=True)
    with open(OUT / "execution.log", "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


# ---------------------------------------------------------------- metrics
def contingency(y: np.ndarray, lab: np.ndarray, ny: int) -> np.ndarray:
    lab = np.unique(lab, return_inverse=True)[1]
    nl = int(lab.max()) + 1
    return np.bincount(y * nl + lab, minlength=ny * nl).reshape(ny, nl)


def count_metrics(C: np.ndarray, actor_mask: np.ndarray) -> dict:
    """Metrics that need only the contingency table (rows = actors, columns = clusters)."""
    n = C.sum()
    size = C.sum(axis=0)
    rows = C[actor_mask]
    rows = rows[rows.sum(axis=1) > 0]
    tot = rows.sum(axis=1)
    p = rows / tot[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -np.nansum(np.where(p > 0, p * np.log2(p), 0.0), axis=1)
    q = size[size > 0] / n
    return dict(Purity=float(C.max(axis=0).sum() / n),
                Macro_Dominant_Share=float((rows.max(axis=1) / tot).mean()),
                Macro_Entropy_bits=float(ent.mean()),
                Macro_Fragmentation=float((rows > 0).sum(axis=1).mean()),
                Largest_Cluster_Share=float(size.max() / n),
                Effective_Clusters=float(np.exp(-(q * np.log(q)).sum())),
                Clusters=int((size > 0).sum()), Singleton_Clusters=int((size == 1).sum()))


def all_metrics(y: np.ndarray, lab: np.ndarray, ny: int, actor_mask: np.ndarray) -> dict:
    from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score
    d = count_metrics(contingency(y, lab, ny), actor_mask)
    d["AMI"] = float(adjusted_mutual_info_score(y, lab))
    d["ARI"] = float(adjusted_rand_score(y, lab))
    return d


def boot_stats(y, labs_avf, labs_idv, idx, ny, actor_mask) -> np.ndarray:
    """Seed-mean metric differences (AVF-HF - i-DarkVec) on one resample; returns [avf..., idv...] means."""
    out = []
    yy = y[idx]
    for labs in (labs_avf, labs_idv):
        acc = np.zeros(len(BOOT_METRICS))
        for lab in labs:
            m = all_metrics(yy, lab[idx], ny, actor_mask)
            acc += np.array([m[k] for k in BOOT_METRICS])
        out.append(acc / len(labs))
    return np.concatenate(out)


def _boot_chunk(args):
    y, labs_avf, labs_idv, idx_list, ny, actor_mask = args
    return np.vstack([boot_stats(y, labs_avf, labs_idv, idx, ny, actor_mask) for idx in idx_list])


def stratified_indices(groups: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    return np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups])


# ---------------------------------------------------------------- i-DarkVec with end-of-day snapshots
def idv_train_with_snapshots(I, frame: pd.DataFrame, seed: int):
    """M.idv_train preprocessing and I.incremental_train_idarkvec's loop, unchanged, recording each active IP's
    vector at the end of each day. The final model is checked against M.idv_train (identical arrays)."""
    from gensim.models import Word2Vec
    d = frame.copy()
    d["date"] = d["timestamp"].dt.date
    d["service"] = I.auto_defined_service_mapper(d, top_n=I.TOP_N_PORTS)
    train = d[["src_ip", "dst_port", "timestamp", "date", "service"]]
    model, snaps = None, []
    for day, day_df in train.groupby("date", sort=True):
        daily_corpus = I.build_daily_corpus(day_df)
        if not daily_corpus:
            continue
        if model is None:
            model = Word2Vec(sentences=daily_corpus, vector_size=I.EMBED_DIM, window=I.WINDOW, sg=1,
                             negative=I.NEGATIVE, workers=1, min_count=I.MIN_COUNT, epochs=I.EPOCHS_PER_BATCH,
                             sample=I.SUBSAMPLE, seed=seed)
        else:
            model.build_vocab(daily_corpus, update=True)
            model.train(daily_corpus, total_examples=len(daily_corpus), epochs=I.EPOCHS_PER_BATCH)
        act = [ip for ip in pd.unique(day_df["src_ip"].astype(str)) if ip in model.wv.key_to_index]
        if act:
            snaps.append(pd.DataFrame(np.vstack([model.wv[ip] for ip in act]).astype(np.float32),
                                      index=pd.MultiIndex.from_arrays([[str(day)] * len(act), act],
                                                                      names=["date", "src_ip"])))
    e = I.export_embeddings(model)
    final = pd.DataFrame(e.iloc[:, 1:].to_numpy(np.float32), index=pd.Index(e["src_ip"].astype(str), name="src_ip"))
    return final, pd.concat(snaps)


# ---------------------------------------------------------------- main
def main() -> None:
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "execution.log").write_text("", encoding="utf-8")
    cfg = dict(written_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), **DESIGN,
               inputs={str(p.relative_to(REPO.parent)): M.sha256_file(p)
                       for p in (M.D1_DATA, M.D1_IDV, R3 / "cluster_assignments.csv",
                                 *sorted((R3 / "cache").glob("*.npz")),
                                 REPO / "scripts" / "fixed_backbone_reference.py",
                                 REPO / "scripts" / "idarkvec_reference.py")},
               environment=dict(python=platform.python_version(), platform=platform.platform(), threads=THREADS))
    (OUT / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    log("config.json written (design and decision rules fixed before any metric is computed)")

    import torch
    torch.set_num_threads(THREADS)
    import fast_daily_features as F                                       # noqa: F401  (imported as in R3C4_C5)
    import fixed_backbone_reference as R
    import idarkvec_reference as I
    from joblib import Parallel, delayed
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_samples, silhouette_score
    from sklearn.preprocessing import normalize
    CFG = R.CFG
    checks: dict = {}
    stored = pd.read_csv(R3 / "cluster_assignments.csv", dtype={"src_ip": str})

    # ============================================================ Dataset I: V2 AVF-HF (same steps as R3C4_C5)
    df1 = R.load_dataset(M.D1_DATA)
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
    R.A3_SCORE_THRESHOLD = float(calibrator.aggregate_thresholds_["A3"])
    eval_daily, eval_probs = factory.build_daily(eval_df)
    eval_scores = calibrator.transform(eval_daily)
    R.cal_daily, R.eval_daily, R.cal_scores, R.eval_scores = cal_daily, eval_daily, cal_scores, eval_scores
    R.X_cal_unregulated = R.build_feature_matrix(cal_daily, cal_probs, False, None)
    R.X_cal_a1 = R.build_feature_matrix(cal_daily, cal_probs, True, cal_scores)
    R.X_eval_a1 = R.build_feature_matrix(eval_daily, eval_probs, True, eval_scores)
    labels1 = R.build_label_audit(df1).set_index("src_ip")
    log(f"D-I loaded: holdout cohort {len(d1_cohort):,} IPs, {len(eval_daily):,} IP-days")

    K, avf_ip, avf_day = {}, {}, {}
    for seed in SEEDS:
        enc = R.SharedEncoder(seed).fit(R.X_cal_unregulated)
        Xc, _, _ = R.pool_classical_representation(enc.transform(R.X_cal_unregulated), cal_daily, None)
        K[seed], _ = R.select_k_on_calibration(Xc, seed)
        Xa, ipa, _ = R.make_variant_representation(enc, ("A1", "A2", "A3"), "holdout")
        avf_ip[seed] = pd.DataFrame(Xa, index=pd.Index(ipa, name="src_ip")).reindex(d1_cohort)
        Z = enc.transform(R.X_eval_a1)
        Z = R.apply_a2_temporal_smoothing(Z, eval_daily.index, eval_scores["A2"])
        di = eval_daily.index
        avf_day[seed] = pd.DataFrame(Z, index=pd.MultiIndex.from_arrays(
            [pd.to_datetime(di.get_level_values("date")).strftime("%Y-%m-%d"),
             di.get_level_values("src_ip").astype(str)], names=["date", "src_ip"]))
        log(f"D-I AVF-HF seed {seed}: K = {K[seed]}")
    checks["D1_K_per_seed"] = K

    # ============================================================ Dataset I: i-DarkVec (holdout records of the cohort)
    raw1 = pd.read_csv(M.D1_DATA)
    idv1 = M.read_idv_frame(M.D1_IDV, {"remote_ip": "src_ip", "local_port": "dst_port", "attack_time": "timestamp",
                                       "Threat_Actor": "Threat_Actor"})
    if len(idv1) != len(raw1) or not (idv1["src_ip"].values == raw1["remote_ip"].astype(str).values).all():
        raise RuntimeError("i-DarkVec input does not match Dataset I row for row")
    del raw1
    idv1["date"] = idv1["timestamp"].dt.floor("D")
    hold_idv = idv1[(idv1["date"] >= cutoff) & idv1["src_ip"].isin(d1_cohort)].drop(columns=["date"])
    if not (len(hold_idv) == len(eval_df) and hold_idv.groupby("src_ip").size().sort_index().equals(
            eval_df.groupby("src_ip").size().sort_index())):
        raise RuntimeError("i-DarkVec holdout input differs from the AVF-HF holdout input")
    idv_ip, idv_day, snap_ok = {}, {}, {}
    for seed in SEEDS:
        E, _ = M.idv_train(I, hold_idv, seed)
        Ef, S = idv_train_with_snapshots(I, hold_idv, seed)
        snap_ok[seed] = bool(E.index.equals(Ef.index) and np.array_equal(E.to_numpy(), Ef.to_numpy()))
        idv_ip[seed], idv_day[seed] = E, S
        log(f"D-I i-DarkVec seed {seed}: {len(E):,} IPs, {len(S):,} IP-day snapshots, snapshot run identical "
            f"to idv_train: {snap_ok[seed]}")
    checks["D1_snapshot_run_identical_to_idv_train"] = snap_ok
    del idv1, df1

    vocab = set(idv_ip[SEEDS[0]].index)
    if any(set(idv_ip[s].index) != vocab for s in SEEDS):
        raise RuntimeError("embedded IP set differs between seeds")
    c1 = sorted(set(d1_cohort) & vocab)
    y1_lab = labels1.loc[c1, "actor_label"]
    if (labels1.loc[c1, "label_status"] != "eligible").any():
        raise RuntimeError("D-I cohort contains IPs without an eligible label")

    # ============================================================ Dataset II: cached representations
    st2 = stored[(stored.dataset == "D-II")]
    first2 = st2[(st2.seed == SEEDS[0]) & (st2.method == "AVF-HF")].drop_duplicates("src_ip")
    c2 = sorted(first2.src_ip)
    y2_lab = first2.set_index("src_ip").loc[c2, "actor"]
    if (st2.groupby("src_ip").actor.nunique() > 1).any():
        raise RuntimeError("D-II stored actor labels are not unique per IP")
    rep2 = {}
    for seed in SEEDS:
        for m, name in (("AVF-HF", "avfhf"), ("i-DarkVec", "idv")):
            hit = M.cache_get(f"D2_{name}_seed{seed}")
            if hit is None:
                raise RuntimeError(f"missing R3C4_C5 cache for D2 {name} seed {seed}")
            rep2[(m, seed)] = hit[0].reindex(c2)
            if rep2[(m, seed)].isna().any().any():
                raise RuntimeError(f"D-II {m} seed {seed}: missing vectors")

    # ============================================================ assemble analyses
    data = {}
    data[("D-I", "IP")] = dict(
        items=np.array(c1), ip_of=np.array(c1), y=y1_lab.to_numpy(),
        X={(m, s): normalize((avf_ip if m == "AVF-HF" else idv_ip)[s].reindex(c1).to_numpy(np.float32))
           for m in ("AVF-HF", "i-DarkVec") for s in SEEDS})
    data[("D-II", "IP")] = dict(items=np.array(c2), ip_of=np.array(c2), y=y2_lab.to_numpy(),
                                X={k: normalize(v.to_numpy(np.float32)) for k, v in rep2.items()})
    common_days = None
    for s in SEEDS:
        a = set(avf_day[s].index[avf_day[s].index.get_level_values("src_ip").isin(c1)])
        b = set(idv_day[s].index)
        cs = a & b
        common_days = cs if common_days is None else common_days & cs
    common_days = sorted(common_days, key=lambda t: (t[1], t[0]))
    cd_idx = pd.MultiIndex.from_tuples(common_days, names=["date", "src_ip"])
    ipday_ips = cd_idx.get_level_values("src_ip").to_numpy()
    n_avf_days = int(avf_day[SEEDS[0]].index.get_level_values("src_ip").isin(c1).sum())
    checks["D1_IP_day_coverage"] = dict(avfhf_ip_days_of_cohort=n_avf_days, common_ip_days=len(common_days),
                                        avfhf_ip_days_without_idarkvec_vector=n_avf_days - len(common_days),
                                        ips_with_common_ip_days=int(len(set(ipday_ips))))
    data[("D-I", "IP-day")] = dict(
        items=np.arange(len(common_days)), ip_of=ipday_ips, y=y1_lab.reindex(ipday_ips).to_numpy(),
        X={(m, s): normalize((avf_day if m == "AVF-HF" else idv_day)[s].reindex(cd_idx).to_numpy(np.float32))
           for m in ("AVF-HF", "i-DarkVec") for s in SEEDS})
    for key, d in data.items():
        for k2, X in d["X"].items():
            if np.isnan(X).any():
                raise RuntimeError(f"{key} {k2}: missing vectors")
    del avf_day, idv_day
    log("analyses: " + ", ".join(f"{k[0]} {k[1]}: {len(v['y']):,} items" for k, v in data.items()) +
        f"; IP-day coverage {checks['D1_IP_day_coverage']}")

    # ============================================================ partitions
    part = {}                              # (dataset, unit, partition, method, seed) -> labels
    verify = {}
    for (ds, unit), d in data.items():
        for m in ("AVF-HF", "i-DarkVec"):
            for s in SEEDS:
                X = d["X"][(m, s)]
                if unit == "IP":
                    if m == "i-DarkVec":
                        lab = M.louvain_labels(I, X, list(d["items"]), s)
                    else:
                        lab = KMeans(n_clusters=K[s], n_init=CFG.final_kmeans_n_init, random_state=s).fit_predict(X)
                    part[(ds, unit, "native", m, s)] = lab
                    ref = stored[(stored.dataset == ds) & (stored.method == m) & (stored.seed == s)] \
                        .drop_duplicates("src_ip").set_index("src_ip").loc[d["items"], "cluster"].to_numpy()
                    verify[f"{ds}/{m}/{s}"] = bool(np.array_equal(lab, ref))
                for k in K_GRID:
                    part[(ds, unit, f"kmeans_k{k}", m, s)] = KMeans(
                        n_clusters=k, n_init=SWEEP_N_INIT_IP if unit == "IP" else SWEEP_N_INIT_IPDAY,
                        random_state=s).fit_predict(X)
            log(f"{ds} {unit} {m}: partitions done")
    np.savez_compressed(OUT / "partitions.npz", **{"|".join(map(str, k)): v.astype(np.int32)
                                                   for k, v in part.items()})
    checks["native_assignments_identical_to_R3C4_C5"] = verify
    if not all(verify.values()):
        log(f"WARNING: native assignments differ from R3C4_C5 for {[k for k, v in verify.items() if not v]}")

    # ============================================================ observed metrics, reference partitions
    rng = np.random.default_rng(RNG_SEED)
    rows, null_rows, actor_rows = [], [], []
    for (ds, unit), d in data.items():
        actors, y = np.unique(d["y"], return_inverse=True)
        d["yi"], d["actors"] = y, actors
        ny = len(actors)
        ip_counts = pd.Series(d["ip_of"]).groupby(d["y"]).nunique().reindex(actors).to_numpy()
        mask = ip_counts >= MIN_ACTOR_IPS
        d["mask"] = mask
        sil_idx = np.arange(len(y)) if unit == "IP" else np.sort(
            np.random.default_rng(RNG_SEED).choice(len(y), min(SIL_SAMPLE_IPDAY, len(y)), replace=False))
        one = count_metrics(contingency(y, np.zeros(len(y), int), ny), mask)
        null_rows.append(dict(dataset=ds, unit=unit, partition="one_cluster", method="(any)", seed=None,
                              **{f"{k}_null_mean": v for k, v in one.items()}, AMI_null_mean=0.0, ARI_null_mean=0.0))
        for (ds2, u2, p, m, s), lab in part.items():
            if (ds2, u2) != (ds, unit):
                continue
            X = d["X"][(m, s)]
            obs = all_metrics(y, lab, ny, mask)
            sil = float(silhouette_score(X[sil_idx], lab[sil_idx], metric="cosine")) \
                if 1 < len(np.unique(lab[sil_idx])) < len(sil_idx) else np.nan
            perms = [count_metrics(contingency(y, rng.permutation(lab), ny), mask) for _ in range(N_PERM)]
            pm = pd.DataFrame(perms)
            rows.append(dict(dataset=ds, unit=unit, partition=p, method=m, seed=s, n_items=len(y), **obs,
                             Silhouette=sil,
                             **{f"{k}_excess_over_random": obs[k] - pm[k].mean()
                                for k in ("Purity", "Macro_Dominant_Share", "Macro_Entropy_bits",
                                          "Macro_Fragmentation")}))
            null_rows.append(dict(dataset=ds, unit=unit, partition=p, method=m, seed=s,
                                  **{f"{k}_null_mean": pm[k].mean() for k in pm.columns},
                                  **{f"{k}_null_p95": pm[k].quantile(0.95) for k in
                                     ("Purity", "Macro_Dominant_Share")},
                                  **{f"{k}_null_p05": pm[k].quantile(0.05) for k in
                                     ("Macro_Entropy_bits", "Macro_Fragmentation")}))
            if p == "native" or (unit == "IP-day" and p == "kmeans_k10"):
                C = contingency(y, lab, ny)
                perm_C = [contingency(y, rng.permutation(lab), ny) for _ in range(N_PERM)]
                for i, a in enumerate(actors):
                    r = C[i]
                    pr = np.array([[pc[i].max() / pc[i].sum(), M.entropy_bits(pc[i])] for pc in perm_C])
                    actor_rows.append(dict(dataset=ds, unit=unit, partition=p, method=m, seed=s, actor=a,
                                           items=int(r.sum()), IPs=int(ip_counts[i]),
                                           Dominant_Share=r.max() / r.sum(), Entropy_bits=M.entropy_bits(r),
                                           Clusters_Occupied=int((r > 0).sum()),
                                           Dominant_Share_random=pr[:, 0].mean(), Entropy_bits_random=pr[:, 1].mean()))
        log(f"{ds} {unit}: observed and reference metrics done")
    obs_df = pd.DataFrame(rows)
    null_df = pd.DataFrame(null_rows)
    act_df = pd.DataFrame(actor_rows)
    act_df["Dominant_Share_excess"] = act_df.Dominant_Share - act_df.Dominant_Share_random
    act_df["Entropy_excess"] = act_df.Entropy_bits - act_df.Entropy_bits_random
    obs_df.to_csv(OUT / "partition_metrics_by_seed.csv", index=False)
    null_df.to_csv(OUT / "reference_partitions.csv", index=False)
    act_df.to_csv(OUT / "actor_metrics_vs_random.csv", index=False)

    # ============================================================ bootstrap
    boot_rows = []
    for (ds, unit), d in data.items():
        y, mask, ny = d["yi"], d["mask"], len(d["actors"])
        ips = pd.Series(d["ip_of"])
        ip_list = ips.unique()
        ip_actor = pd.Series(y, index=d["ip_of"]).groupby(level=0).first().reindex(ip_list).to_numpy()
        pos_of_ip = ips.groupby(ips.values).indices if unit == "IP-day" else None
        groups = [np.flatnonzero(ip_actor == a) for a in range(ny)]
        plist = ["native"] if unit == "IP" else []
        plist += [f"kmeans_k{k}" for k in K_GRID]
        for p, scheme in [(p, sc) for p in plist for sc in ("bootstrap", "halfsample")]:
            B = B_NATIVE if p == "native" else (B_SWEEP if unit == "IP" else B_IPDAY)
            brng = np.random.default_rng([RNG_SEED, len(boot_rows) // (2 * len(BOOT_METRICS)),
                                          0 if scheme == "bootstrap" else 1])
            idx_list = []
            for _ in range(B):
                if scheme == "bootstrap":
                    sel = ip_list[stratified_indices(groups, brng)]
                else:
                    sel = ip_list[np.concatenate([brng.choice(g, max(1, len(g) // 2), replace=False)
                                                  for g in groups])]
                idx_list.append(np.concatenate([pos_of_ip[i] for i in sel]) if unit == "IP-day"
                                else pd.Index(ip_list).get_indexer(sel))
            labs_a = [part[(ds, unit, p, "AVF-HF", s)] for s in SEEDS]
            labs_i = [part[(ds, unit, p, "i-DarkVec", s)] for s in SEEDS]
            chunks = np.array_split(np.arange(B), THREADS * 2)
            tt = time.perf_counter()
            res = Parallel(n_jobs=THREADS)(delayed(_boot_chunk)(
                (y, labs_a, labs_i, [idx_list[j] for j in c], ny, mask)) for c in chunks if len(c))
            res = np.vstack(res)
            full = boot_stats(y, labs_a, labs_i, np.arange(len(y)), ny, mask)
            nm = len(BOOT_METRICS)
            for j, met in enumerate(BOOT_METRICS):
                diff = res[:, j] - res[:, nm + j]
                if scheme == "bootstrap":
                    lo, hi = np.percentile(diff, [2.5, 97.5])
                else:
                    lo, hi = (full[j] - full[nm + j]) + np.percentile(diff - diff.mean(), [2.5, 97.5])
                o = DIRECTION[met]
                if (o > 0 and lo > 0) or (o < 0 and hi < 0):
                    reading = "AVF-HF better"
                elif (o > 0 and hi < 0) or (o < 0 and lo > 0):
                    reading = "i-DarkVec better"
                else:
                    reading = "no supported difference"
                boot_rows.append(dict(dataset=ds, unit=unit, partition=p, scheme=scheme, metric=met, B=B,
                                      avfhf=full[j], idarkvec=full[nm + j], diff_avfhf_minus_idarkvec=full[j] - full[nm + j],
                                      ci95_lo=lo, ci95_hi=hi, higher_is_better=o > 0, reading=reading))
            log(f"{ds} {unit} {p}: {scheme} B={B} in {time.perf_counter() - tt:.0f} s")
    boot = pd.DataFrame(boot_rows)
    boot.to_csv(OUT / "bootstrap_differences.csv", index=False)

    # ============================================================ readings
    readings = {}
    for (ds, unit), scheme in [(k, sc) for k in data for sc in ("halfsample", "bootstrap")]:
        b = boot[(boot.dataset == ds) & (boot.unit == unit) & (boot.scheme == scheme)]
        r = {}
        if unit == "IP":
            nat = b[b.partition == "native"].set_index("metric").reading
            if nat["AMI"] == nat["ARI"] and nat["AMI"] != "no supported difference":
                r["headline_native"] = nat["AMI"]
            else:
                r["headline_native"] = "mixed or no supported difference"
            r["native"] = nat.to_dict()
        kg = b[b.partition.str.startswith("kmeans")]
        for met in ("AMI", "ARI"):
            rr = kg[kg.metric == met].reading
            r[f"k_grid_{met}"] = {x: int((rr == x).sum()) for x in
                                  ("AVF-HF better", "i-DarkVec better", "no supported difference")}
        n = len(K_GRID)
        if all(r[f"k_grid_{m}"]["AVF-HF better"] == n for m in ("AMI", "ARI")):
            r["k_grid"] = "AVF-HF better across k"
        elif all(r[f"k_grid_{m}"]["i-DarkVec better"] == n for m in ("AMI", "ARI")):
            r["k_grid"] = "i-DarkVec better across k"
        else:
            r["k_grid"] = "depends on k"
        readings.setdefault(scheme, {})[f"{ds} {unit}"] = r
    checks["readings"] = readings
    checks["runtime_s"] = round(time.perf_counter() - t0)
    (OUT / "checks.json").write_text(json.dumps(checks, indent=2, default=str), encoding="utf-8")
    log(f"readings: {json.dumps(readings)}")

    import report_robustness
    report_robustness.write(OUT, DESIGN, checks, obs_df, null_df, act_df, boot, K_GRID, SEEDS)
    log(f"finished in {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    if "--report-only" in sys.argv:
        sys.path.insert(0, str(HERE))
        import report_robustness
        report_robustness.write(OUT, DESIGN, json.loads((OUT / "checks.json").read_text(encoding="utf-8")),
                                pd.read_csv(OUT / "partition_metrics_by_seed.csv"),
                                pd.read_csv(OUT / "reference_partitions.csv"),
                                pd.read_csv(OUT / "actor_metrics_vs_random.csv"),
                                pd.read_csv(OUT / "bootstrap_differences.csv"), K_GRID, SEEDS)
    else:
        sys.path.insert(0, str(HERE))
        main()
