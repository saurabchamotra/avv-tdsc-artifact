"""
Clustering-quality metrics and per-actor reporting.

Actor labels are accessed ONLY here, after clustering, for external
evaluation -- never as representation, diagnostic, or clustering
inputs (Sec. III-A).
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd
from scipy.stats import entropy as _entropy
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    davies_bouldin_score,
    silhouette_samples,
    silhouette_score,
)


def purity(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    df = pd.DataFrame({"true": labels_true, "pred": labels_pred})
    correct = df.groupby("pred")["true"].agg(lambda s: s.value_counts().max())
    return float(correct.sum() / len(df))


def cluster_entropy(labels_pred: np.ndarray) -> float:
    counts = np.bincount(pd.factorize(labels_pred)[0])
    p = counts / counts.sum()
    return float(_entropy(p, base=np.e))


def global_metrics(Z: np.ndarray, labels_pred: np.ndarray,
                    labels_true: np.ndarray | None = None) -> dict:
    out = {}
    if len(set(labels_pred)) >= 2:
        out["silhouette"] = float(silhouette_score(Z, labels_pred))
        out["dbi"] = float(davies_bouldin_score(Z, labels_pred))
    else:
        out["silhouette"], out["dbi"] = float("nan"), float("nan")

    out["n_clusters"] = int(len(set(labels_pred)))
    out["entropy"] = cluster_entropy(labels_pred)

    if labels_true is not None:
        mask = pd.notna(labels_true)
        if mask.sum() > 1:
            out["ami"] = float(adjusted_mutual_info_score(labels_true[mask], labels_pred[mask]))
            out["ari"] = float(adjusted_rand_score(labels_true[mask], labels_pred[mask]))
            out["purity"] = purity(labels_true[mask], labels_pred[mask])
    return out


def per_actor_report(Z: np.ndarray, labels_pred: np.ndarray,
                      actors: np.ndarray) -> pd.DataFrame:
    """Per-actor Purity / Entropy / Silhouette / #clusters, in the
    style of Tables VII, XI, and XII."""
    if len(set(labels_pred)) >= 2:
        sil = silhouette_samples(normalize_safe(Z), labels_pred)
    else:
        sil = np.zeros(len(labels_pred))

    rows = []
    for actor in sorted(pd.unique(actors[pd.notna(actors)])):
        idx = np.where(actors == actor)[0]
        if len(idx) == 0:
            continue
        labs = labels_pred[idx]
        purity_val = Counter(labs).most_common(1)[0][1] / len(idx)
        counts = np.array(list(Counter(labs).values()), dtype=float)
        ent = float(_entropy(counts / counts.sum(), base=np.e))

        rows.append(dict(
            Threat_Actor=actor,
            IPs=len(idx),
            Purity=round(purity_val, 4),
            Entropy=round(ent, 4),
            Silhouette=round(float(np.mean(sil[idx])), 4),
            Clusters=len(set(labs)),
        ))
    return pd.DataFrame(rows)


def normalize_safe(Z: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(Z, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return Z / norms
