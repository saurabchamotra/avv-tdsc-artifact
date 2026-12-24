"""
i-DarkVec baseline -- Sec. V-B:

    vector_size=200, window=10, sg=1, negative=10, epochs=20

Incremental skip-gram over per-IP port sequences, one embedding per
source IP, clustered with the same auto-k KMeans selection used
elsewhere in this artifact so that the comparison in Table XI is
apples-to-apples on clustering procedure, differing only in the
representation being clustered.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from gensim.models import Word2Vec

IDARKVEC_CONFIG = dict(vector_size=200, window=10, sg=1, negative=10, epochs=20)


def build_idarkvec_embeddings(df: pd.DataFrame, seed: int = 17) -> tuple[np.ndarray, list[str]]:
    seqs = (
        df.sort_values("attack_time")
        .groupby("remote_ip")["local_port"]
        .apply(lambda s: [str(p) for p in s])
    )
    ips = seqs.index.tolist()

    model = Word2Vec(
        sentences=seqs.tolist(),
        min_count=1,
        seed=seed,
        workers=1,
        **IDARKVEC_CONFIG,
    )

    Z = []
    for ip in ips:
        ports = seqs.loc[ip]
        vecs = [model.wv[p] for p in ports if p in model.wv]
        Z.append(np.mean(vecs, axis=0) if vecs else np.zeros(IDARKVEC_CONFIG["vector_size"]))

    return np.vstack(Z), ips
