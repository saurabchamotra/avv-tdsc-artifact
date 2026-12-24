"""
Auto-k clustering with HDBSCAN fallback — Algorithm 1, line 15:
`C <- Cluster_{b*}(normalize(Z), k*)`.

k* and the clustering branch b* (KMeans vs. HDBSCAN) are selected once
on the calibration partition using Silhouette only, then held fixed
for locked evaluation (Sec. VII-A, VII-C: "Silhouette is not used to
select the number of clusters or clustering algorithm on the
observations used for final performance reporting").

A minimum-cluster-size guard is applied to the Silhouette argmax
search to avoid over-fragmentation into many tiny singleton-like
clusters, which trivially inflates Silhouette without producing
analytically meaningful groupings.
"""
from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize

try:
    import hdbscan as _hdbscan
    HDBSCAN_AVAILABLE = True
except ImportError:
    HDBSCAN_AVAILABLE = False


def select_k_and_branch(Z_calib: np.ndarray, k_min: int = 4, k_max: int = 24,
                         min_cluster_frac: float = 0.02, seed: int = 17):
    """Select k* (KMeans) and compare against an HDBSCAN branch on the
    calibration partition only; return (k_star, branch)."""
    Zn = normalize(Z_calib)
    n = Zn.shape[0]
    min_size = max(2, int(min_cluster_frac * n))

    best_k, best_score = k_min, -1.0
    for k in range(k_min, min(k_max, n - 1) + 1):
        labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(Zn)
        sizes = np.bincount(labels)
        if sizes.min() < min_size:
            continue  # over-fragmentation guard
        if len(set(labels)) < 2:
            continue
        score = silhouette_score(Zn, labels)
        if score > best_score:
            best_score, best_k = score, k

    branch = "kmeans"
    kmeans_score = best_score

    if HDBSCAN_AVAILABLE:
        hdb = _hdbscan.HDBSCAN(min_cluster_size=max(5, min_size))
        hdb_labels = hdb.fit_predict(Zn)
        non_noise = hdb_labels != -1
        if non_noise.sum() > 1 and len(set(hdb_labels[non_noise])) >= 2:
            hdb_score = silhouette_score(Zn[non_noise], hdb_labels[non_noise])
            if hdb_score > kmeans_score:
                branch = "hdbscan"

    return best_k, branch


def cluster(Z: np.ndarray, k_star: int, branch: str, seed: int = 17):
    Zn = normalize(Z)
    if branch == "hdbscan" and HDBSCAN_AVAILABLE:
        min_size = max(5, int(0.02 * Zn.shape[0]))
        labels = _hdbscan.HDBSCAN(min_cluster_size=min_size).fit_predict(Zn)
        return labels
    return KMeans(n_clusters=k_star, n_init=10, random_state=seed).fit_predict(Zn)
