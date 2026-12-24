"""
Matched source-IP metrics: one implementation for both methods.

Every function takes one vector and one cluster label per source IP. Actor labels are used only here, after
clustering. Definitions follow the original Tables XI and XII where they are sound (see experiment_report.md,
"Metric definitions"):

  per actor  Purity          share of the actor's IPs in its largest cluster ("dominant share"; the per-actor
                             "Purity" of Tables XI and XII)
             Silhouette      mean of the actor's per-IP silhouette samples (computed on the complete partition)
             Neg_Silhouette  share of the actor's IPs with a negative silhouette sample
             Entropy         Shannon entropy, in bits, of the actor's distribution over clusters
             Fragmentation   number of distinct clusters holding the actor's IPs
             DBI_actor       Davies-Bouldin index of the actor's IPs under their clusters (the actor-internal
                             definition of Table XII); undefined if the actor occupies < 2 clusters or has no
                             more IPs than occupied clusters
  global     Silhouette, Neg_Silhouette, Purity_global (sum over clusters of the majority-actor count / N),
             AMI, ARI, DBI (complete partition; undefined unless 2 <= clusters < N),
             macro averages of the per-actor metrics (unweighted mean over actors)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (adjusted_mutual_info_score, adjusted_rand_score, davies_bouldin_score,
                             silhouette_samples)
from sklearn.preprocessing import normalize

ACTOR_METRICS = ("Purity", "Silhouette", "Neg_Silhouette", "Entropy", "Fragmentation", "DBI_actor")
GLOBAL_METRICS = ("Silhouette", "Neg_Silhouette", "Purity_global", "AMI", "ARI", "DBI")
# +1: higher is better, -1: lower is better
DIRECTION = dict(Purity=1, Silhouette=1, Neg_Silhouette=-1, Entropy=-1, Fragmentation=-1, DBI_actor=-1,
                 Purity_global=1, AMI=1, ARI=1, DBI=-1)


def space(X: np.ndarray, convention: str) -> np.ndarray:
    """'l2': rows scaled to unit length (i-DarkVec's convention); 'raw': unchanged (Table XII's convention)."""
    X = np.asarray(X, dtype=np.float64)
    if convention == "l2":
        return normalize(X)
    if convention == "raw":
        return X
    raise ValueError(convention)


def entropy_bits(counts: np.ndarray) -> float:
    counts = np.asarray(counts, dtype=float)
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log2(p)).sum()) + 0.0


def evaluate(X: np.ndarray, labels: np.ndarray, actors: np.ndarray) -> tuple[dict, pd.DataFrame, np.ndarray]:
    """Returns (global metrics, per-actor table, per-IP silhouette samples)."""
    labels = np.asarray(labels)
    actors = np.asarray(actors).astype(str)
    lab = np.unique(labels, return_inverse=True)[1]
    k = int(lab.max()) + 1
    n = len(lab)
    sil = silhouette_samples(X, lab, metric="euclidean") if 1 < k < n else np.full(n, np.nan)
    size = np.bincount(lab, minlength=k)
    acts = sorted(set(actors))
    C = np.zeros((len(acts), k), dtype=int)
    ai = {a: i for i, a in enumerate(acts)}
    np.add.at(C, (np.array([ai[a] for a in actors]), lab), 1)
    rows = []
    for a in acts:
        m = actors == a
        cnt = np.bincount(lab[m], minlength=k)
        occ = int((cnt > 0).sum())
        dbi = np.nan
        if occ >= 2 and m.sum() > occ:
            dbi = float(davies_bouldin_score(X[m], lab[m]))
        rows.append(dict(actor=a, IPs=int(m.sum()), Purity=float(cnt.max() / m.sum()),
                         Silhouette=float(np.mean(sil[m])), Neg_Silhouette=float(np.mean(sil[m] < 0)),
                         Entropy=entropy_bits(cnt), Fragmentation=occ, DBI_actor=dbi))
    act = pd.DataFrame(rows)
    g = dict(IPs=n, clusters=k, singleton_clusters=int((size == 1).sum()),
             IPs_in_singleton_clusters=int(size[size == 1].sum()),
             largest_cluster_share=float(size.max() / n),
             Silhouette=float(np.mean(sil)), Neg_Silhouette=float(np.mean(sil < 0)),
             Purity_global=float(C.max(axis=0).sum() / n),
             AMI=float(adjusted_mutual_info_score(actors, lab)), ARI=float(adjusted_rand_score(actors, lab)),
             DBI=float(davies_bouldin_score(X, lab)) if 1 < k < n else np.nan)
    for mtr in ACTOR_METRICS:
        g[f"macro_{mtr}"] = float(act[mtr].mean(skipna=True))
    g["macro_DBI_actor_defined_for"] = int(act["DBI_actor"].notna().sum())
    return g, act, sil


def seed_reading(avf: np.ndarray, idv: np.ndarray, direction: int) -> tuple[int, int, str]:
    """Seed-consistency reading of AVF-HF vs i-DarkVec. Returns (#AVF-HF better, #seeds compared, reading)."""
    a, b = np.asarray(avf, float), np.asarray(idv, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    if not ok.any():
        return 0, 0, "undefined"
    d = direction * (a[ok] - b[ok])
    nb, nw, n = int((d > 0).sum()), int((d < 0).sum()), int(ok.sum())
    if nb == n:
        return nb, n, "AVF-HF better in all seeds"
    if nw == n:
        return nb, n, "i-DarkVec better in all seeds"
    return nb, n, "inconsistent across seeds"
