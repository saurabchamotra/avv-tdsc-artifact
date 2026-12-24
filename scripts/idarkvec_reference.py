"""
i-DarkVec baseline reference implementation (manuscript Table XI).

GENERATED FILE - do not edit by hand. Produced by extract_idarkvec_reference.py, which
copies these definitions verbatim from code cells 0-1 of:

    iDarkvec_final_dependable.ipynb
    sha256 = cda05143295c55a8488b529071a205966d050cb20cdb94c34e1ea82e5249056e

Dropped: the notebook's top-level pipeline (cell 2) and the dataset path constant.
Patches applied (each matched exactly once):
  1. cell 1: 'epochs=EPOCHS_PER_BATCH, min_count=MIN_COUNT, sample=SUBSAMPLE):'
     -> 'epochs=EPOCHS_PER_BATCH, min_count=MIN_COUNT, sample=SUBSAMPLE,\n                               seed=SEED, workers=None):'
     reason: expose the Word2Vec seed and worker count as arguments (defaults keep the notebook's behaviour)
  2. cell 1: 'workers=os.cpu_count() or 4,'
     -> 'workers=(os.cpu_count() or 4) if workers is None else workers,'
     reason: workers=1 is required for a reproducible run; gensim is non-deterministic with several workers
  3. cell 1: 'seed=42'
     -> 'seed=seed'
     reason: the notebook hard-codes seed=42; the evaluation uses the five study seeds
  4. cell 1: "day_df.sort_values('timestamp')"
     -> "day_df.sort_values('timestamp', kind='mergesort')"
     reason: stable sort, so records with identical timestamps keep file order (quicksort tie order is unspecified)
"""


# --- from notebook code cell 0
import os


# --- from notebook code cell 0
import pandas as pd


# --- from notebook code cell 0
import numpy as np


# --- from notebook code cell 0
from datetime import datetime


# --- from notebook code cell 0
from itertools import groupby


# --- from notebook code cell 0
from gensim.models import Word2Vec


# --- from notebook code cell 0
from sklearn.metrics.pairwise import cosine_similarity, cosine_distances


# --- from notebook code cell 0
from sklearn.preprocessing import normalize


# --- from notebook code cell 0
from sklearn.metrics import silhouette_samples, adjusted_mutual_info_score, davies_bouldin_score


# --- from notebook code cell 0
from sklearn.exceptions import NotFittedError


# --- from notebook code cell 0
from scipy.spatial.distance import pdist


# --- from notebook code cell 0
from scipy.stats import entropy


# --- from notebook code cell 0
import networkx as nx


# --- from notebook code cell 0
import community as community_louvain


# --- from notebook code cell 0
EMBED_DIM = 200


# --- from notebook code cell 0
WINDOW = 8


# --- from notebook code cell 0
NEGATIVE = 5


# --- from notebook code cell 0
EPOCHS_PER_BATCH = 5


# --- from notebook code cell 0
MIN_COUNT = 1


# --- from notebook code cell 0
SUBSAMPLE = 1e-3


# --- from notebook code cell 0
SEED = 42


# --- from notebook code cell 0
TOP_N_PORTS = 1000


# --- from notebook code cell 0
MIN_PKTS_PER_SENDER = 30


# --- from notebook code cell 0
K_PRIME = 10


# --- from notebook code cell 0
SIM_PERCENTILE_FLOOR = 80


# --- from notebook code cell 1
def dedup_consecutive(seq):
    """Collapse consecutive duplicates (recommended in i-DarkVec)."""
    return [k for k, _ in groupby(seq)]


# --- from notebook code cell 1
def auto_defined_service_mapper(df, top_n=TOP_N_PORTS):
    """AS: each top-N dst_port becomes its own service; everything else goes to 'other_ports'."""
    top_ports = df['dst_port'].value_counts().head(top_n).index
    def _svc(p):
        return f"port_{int(p)}" if p in top_ports else "other_ports"
    return df['dst_port'].apply(_svc)


# --- from notebook code cell 1
def build_daily_corpus(day_df):
    """
    Build per-service sender sequences (chronological), with consecutive-duplicate collapsing.
    Returns list of lists of sender IPs (strings).
    """
    corpus = []
    for service, sdf in day_df.sort_values('timestamp', kind='mergesort').groupby('service', sort=False):
        seq = list(sdf['src_ip'].astype(str))
        seq = dedup_consecutive(seq)
        if len(seq) >= 2:
            corpus.append(seq)
    return corpus


# --- from notebook code cell 1
def incremental_train_idarkvec(df, embed_dim=EMBED_DIM, window=WINDOW, negative=NEGATIVE,
                               epochs=EPOCHS_PER_BATCH, min_count=MIN_COUNT, sample=SUBSAMPLE,
                               seed=SEED, workers=None):
    """
    True i-DarkVec: train Word2Vec incrementally day-by-day.
    Returns: fitted gensim model.
    """
    model = None
    for day, day_df in df.groupby('date', sort=True):
        daily_corpus = build_daily_corpus(day_df)
        if not daily_corpus:
            continue

        if model is None:
            model = Word2Vec(
                sentences=daily_corpus,
                vector_size=embed_dim,
                window=window,
                sg=1,
                negative=negative,
                workers=(os.cpu_count() or 4) if workers is None else workers,
                min_count=min_count,
                epochs=epochs,
                sample=sample,
                seed=seed
            )
        else:
            # incremental update
            model.build_vocab(daily_corpus, update=True)
            model.train(daily_corpus, total_examples=len(daily_corpus), epochs=epochs)

    if model is None:
        raise RuntimeError("No corpus was created — check your filters or input data.")
    return model


# --- from notebook code cell 1
def export_embeddings(model):
    """Return DataFrame with columns: src_ip, e1..eD, where D=embedding dim."""
    keys = model.wv.index_to_key
    vecs = np.vstack([model.wv[k] for k in keys])
    emb_df = pd.DataFrame(vecs, index=keys)
    emb_df.index.name = 'src_ip'
    emb_df.reset_index(inplace=True)
    return emb_df


# --- from notebook code cell 1
def build_mutual_knn_graph(embedding_matrix, ip_list, kprime=K_PRIME, sim_percentile_floor=SIM_PERCENTILE_FLOOR):
    emb_norm = normalize(embedding_matrix)
    sim = cosine_similarity(emb_norm)
    np.fill_diagonal(sim, 0.0)

    if sim_percentile_floor is not None:
        floor = np.percentile(sim[sim > 0], sim_percentile_floor) if np.any(sim > 0) else 0.0
    else:
        floor = 0.0

    n = sim.shape[0]
    nbrs = np.zeros((n, n), dtype=bool)
    idx = np.argpartition(sim, -kprime, axis=1)[:, -kprime:]
    rows = np.repeat(np.arange(n)[:, None], kprime, axis=1)
    nbrs[rows, idx] = True
    mutual = nbrs & nbrs.T

    G = nx.Graph()
    G.add_nodes_from(ip_list)  # <-- NEW: ensure isolated nodes are present

    for i, ip_i in enumerate(ip_list):
        js = np.where(mutual[i])[0]
        for j in js:
            if i < j:
                w = float(sim[i, j])
                if w >= floor and w > 0.0:
                    G.add_edge(ip_i, ip_list[j], weight=w)
    return G

#def build_knn_graph(embedding_matrix, ip_list, kprime=K_PRIME,sim_percentile_floor=SIM_PERCENTILE_FLOOR):
    """
    Build directed k'-NN graph with cosine similarity weights.
    Returns NetworkX Graph (undirected copy for Louvain).
    """
    emb_norm = normalize(embedding_matrix)
    sim = cosine_similarity(emb_norm)
    np.fill_diagonal(sim, 0.0)
    # Optional global similarity floor (keep strong edges only)
    
    if sim_percentile_floor is not None:
        floor = np.percentile(sim[sim > 0], sim_percentile_floor) if np.any(sim > 0) else 0.0
    else:
        floor = 0.0

    # For each row, mark top-k′ neighbors
    n = sim.shape[0]
    nbrs = np.zeros((n, n), dtype=bool)
    idx = np.argpartition(sim, -kprime, axis=1)[:, -kprime:]
    rows = np.repeat(np.arange(n)[:, None], kprime, axis=1)
    nbrs[rows, idx] = True

    # Mutual edges only
    mutual = nbrs & nbrs.T
    G = nx.DiGraph()
    for i, ip in enumerate(ip_list):
        # indices of top-k' neighbors
        nbr_idx = np.argpartition(sim[i], -kprime)[-kprime:]
        for j in nbr_idx:
            if sim[i, j] > 0:
                G.add_edge(ip, ip_list[j], weight=float(sim[i, j]))

    return G.to_undirected()


# --- from notebook code cell 1
def compute_per_actor_metrics(final_df, embedding_df, embedding_matrix):
    """
    Computes:
      - Threat_Actor-wise: Total_IPs, Purity, Entropy, Avg_Silhouette, Clusters_Used, IntraCluster_Cohesion (cosine)
      - Global: AMI, DBI (added as columns with constant values per row)
    Returns metrics_df (one row per actor).
    """
    out = []

    # Silhouette per IP (only valid if >1 cluster and >1 sample overall)
    try:
        if final_df['cluster'].nunique() > 1 and len(final_df) > 1:
            sil = silhouette_samples(normalize(embedding_df.iloc[:, 1:].values), final_df['cluster'])
        else:
            sil = np.full(len(final_df), np.nan)
    except Exception:
        sil = np.full(len(final_df), np.nan)

    final_df = final_df.copy()
    final_df['silhouette'] = sil

    # Global metrics
    try:
        ami_score = adjusted_mutual_info_score(final_df['Threat_Actor'].astype(str), final_df['cluster'])
    except Exception:
        ami_score = np.nan

    try:
        if final_df['cluster'].nunique() > 1 and len(final_df) > 1:
            dbi_score = davies_bouldin_score(normalize(embedding_df.iloc[:, 1:].values), final_df['cluster'])
        else:
            dbi_score = np.nan
    except Exception:
        dbi_score = np.nan
    # Per-actor metrics
    for actor, group in final_df.groupby('Threat_Actor', dropna=False):
        cluster_counts = group['cluster'].value_counts()
        total = int(cluster_counts.sum())
        purity = (cluster_counts.max() / total) if total > 0 else np.nan
        ent = entropy((cluster_counts / total).values, base=2) if total > 0 else np.nan
        n_clusters = int(cluster_counts.count())

        # NEW: cohesion via cosine distance for consistency with cosine-based graphing
        actor_vecs = embedding_df.loc[
            embedding_df['src_ip'].isin(group['src_ip'])
        ].iloc[:, 1:].values
        if actor_vecs.shape[0] > 1:
            cohesion = float(cosine_distances(actor_vecs).mean())
        else:
            cohesion = np.nan

        out.append({
            'Threat_Actor': actor if pd.notna(actor) else 'Unknown',
            'Total_IPs': total,
            'Purity': purity,
            'Entropy': ent,
            'Avg_Silhouette': float(group['silhouette'].mean()) if np.isfinite(group['silhouette']).any() else np.nan,
            'Clusters_Used': n_clusters,
            'IntraCluster_Cohesion': cohesion,
            'AMI': ami_score,
            'DBI': dbi_score
        })

    metrics_df = pd.DataFrame(out).sort_values('Total_IPs', ascending=False).reset_index(drop=True)
    return metrics_df
#def compute_per_actor_metrics(final_df, embedding_df, embedding_matrix):
    """
    Computes:
      - Threat_Actor-wise: Total_IPs, Purity, Entropy, Avg_Silhouette, Clusters_Used, IntraCluster_Cohesion
      - Global: AMI, DBI (added as columns with constant values per row)
    Returns metrics_df (one row per actor).
    """
    out = []

    # Silhouette per IP (only valid if >1 cluster and >1 sample overall)
    sil = None
    try:
        if final_df['cluster'].nunique() > 1 and len(final_df) > 1:
            sil = silhouette_samples(normalize(embedding_df.iloc[:, 1:].values), final_df['cluster'])
    except Exception:
        sil = None

    if sil is not None:
        final_df = final_df.copy()
        final_df['silhouette'] = sil
    else:
        final_df = final_df.copy()
        final_df['silhouette'] = np.nan

    # Global metrics
    try:
        ami_score = adjusted_mutual_info_score(final_df['Threat_Actor'].astype(str), final_df['cluster'])
    except Exception:
        ami_score = np.nan

    try:
        if final_df['cluster'].nunique() > 1 and len(final_df) > 1:
            dbi_score = davies_bouldin_score(normalize(embedding_df.iloc[:, 1:].values), final_df['cluster'])
        else:
            dbi_score = np.nan
    except Exception:
        dbi_score = np.nan

    # Per-actor metrics
    for actor, group in final_df.groupby('Threat_Actor', dropna=False):
        cluster_counts = group['cluster'].value_counts()
        total = int(cluster_counts.sum())
        purity = (cluster_counts.max() / total) if total > 0 else np.nan
        ent = entropy((cluster_counts / total).values, base=2) if total > 0 else np.nan
        n_clusters = int(cluster_counts.count())

        # Intra-cluster cohesion for the actor: mean pairwise distance among actor vectors
        actor_vecs = embedding_df.loc[embedding_df['src_ip'].isin(group['src_ip'])].iloc[:, 1:].values
        cohesion = np.mean(pdist(actor_vecs)) if actor_vecs.shape[0] > 1 else np.nan

        out.append({
            'Threat_Actor': actor if pd.notna(actor) else 'Unknown',
            'Total_IPs': total,
            'Purity': purity,
            'Entropy': ent,
            'Avg_Silhouette': float(group['silhouette'].mean()) if group['silhouette'].notna().any() else np.nan,
            'Clusters_Used': n_clusters,
            'IntraCluster_Cohesion': cohesion,
            'AMI': ami_score,
            'DBI': dbi_score
        })

    metrics_df = pd.DataFrame(out).sort_values('Total_IPs', ascending=False).reset_index(drop=True)
    return metrics_df
