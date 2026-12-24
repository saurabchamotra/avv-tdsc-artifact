"""
Port Scan Sequence Embedding (PSSE) — used as (i) an A1 co-occurrence
diagnostic component and (ii) the embedding-continuity signal consumed
by the A3 diagnostic (A3_Cos in Algorithm 1, line 9).

This is the same family of representation as the i-DarkVec baseline
(src/baselines/idarkvec.py) but trained at (date, remote_ip)-window
granularity for diagnostic use, rather than per-IP for clustering.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from gensim.models import Word2Vec


def train_psse(port_sequences: pd.Series, vector_size: int = 32,
                window: int = 8, min_count: int = 1, epochs: int = 10,
                seed: int = 17) -> dict:
    """Train a skip-gram model over per-window port sequences and return
    one embedding per (day, remote_ip) window (mean-pooled port vectors)."""
    sentences = [seq for seq in port_sequences.values if len(seq) > 0]

    model = Word2Vec(
        sentences=sentences,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        sg=1,
        negative=10,
        epochs=epochs,
        seed=seed,
        workers=1,
    )

    embeddings = {}
    for key, seq in port_sequences.items():
        vecs = [model.wv[p] for p in seq if p in model.wv]
        embeddings[key] = (
            np.mean(vecs, axis=0) if vecs else np.zeros(vector_size)
        )
    return embeddings
