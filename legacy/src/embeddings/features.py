"""
Base (date, remote_ip) feature construction — Algorithm 1, lines 1-6.

    df[date] <- floor(to_datetime(df[date]))
    grp <- df.groupby([date, remote_ip])
    feat_base <- grp[local_port].agg(req=count, uniq=nunique)
    doc <- join(grp[local_port].apply(list))
    BOW <- CountVectorizer(TOPK)[doc]
    feat_base <- feat_base join BOW on (date, remote_ip)

This module produces the same per-(date, IP) observation table consumed
by both the AVF diagnostic stage (src/avf/indicators.py) and the
AVF-HF regulation/autoencoder stage (src/avf_hf).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def build_base_features(df: pd.DataFrame, top_k_ports: int = 50):
    """
    Returns
    -------
    feat_base : pd.DataFrame indexed by (day, remote_ip) with columns
        req, uniq, plus one Bag-of-Ports column per top-K global port.
    port_sequences : pd.Series indexed by (day, remote_ip), each entry a
        chronologically ordered list of ports visited in that window
        (consumed by the PSSE embedding in src/avf/psse.py).
    top_ports : list[int] the global top-K ports used for the BOW block.
    """
    grp = df.groupby(["day", "remote_ip"])

    feat_base = grp["local_port"].agg(req="count", uniq="nunique")

    top_ports = df["local_port"].value_counts().head(top_k_ports).index.tolist()
    port_pos = {p: i for i, p in enumerate(top_ports)}

    bow_rows = {}
    seq_rows = {}
    for key, g in grp:
        ports_sorted = g.sort_values("attack_time")["local_port"].tolist()
        seq_rows[key] = [str(p) for p in ports_sorted]

        vec = np.zeros(len(top_ports), dtype=np.float64)
        for p, c in g["local_port"].value_counts().items():
            if p in port_pos:
                vec[port_pos[p]] = c
        bow_rows[key] = vec

    bow_df = pd.DataFrame.from_dict(
        bow_rows, orient="index",
        columns=[f"port_{p}" for p in top_ports],
    )
    bow_df.index = pd.MultiIndex.from_tuples(bow_df.index, names=["day", "remote_ip"])

    feat_base = feat_base.join(bow_df, how="left").fillna(0.0)

    port_sequences = pd.Series(seq_rows)
    port_sequences.index = pd.MultiIndex.from_tuples(
        port_sequences.index, names=["day", "remote_ip"]
    )

    return feat_base, port_sequences, top_ports
