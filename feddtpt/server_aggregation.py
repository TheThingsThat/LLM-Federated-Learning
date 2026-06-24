"""
FedDTPT server-side aggregation -- the paper's Algorithm 2.

STATUS: implemented but NOT yet wired into a federated loop. This milestone ships
the single-client optimizer; multi-client rounds are the next step. The functions
below are the building blocks the server needs:

  1. attention_weights()  -- semantic-similarity attention over all clients' tokens
                             (Eq. 5 cosine similarity, Eq. 6 cross-client sum, softmax).
  2. elbow_eps()          -- k-distance elbow detection to pick DBSCAN's epsilon.
  3. dbscan_filter()      -- density cluster the token embeddings, keep the highest-
                             attention representative per cluster, reorder by position
                             -> the consolidated global prompt.

Inputs are produced by MLMProposer.embed_token() on each client's optimized prompt.
"""

from __future__ import annotations

from typing import List, Sequence

import numpy as np


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    norm[norm == 0] = 1.0
    return x / norm


def attention_weights(embeddings: np.ndarray, client_ids: Sequence[int]) -> np.ndarray:
    """Per-token attention weight (Eq. 5-6).

    w_n = sum over tokens belonging to *other* clients of cosine(e_n, e_m),
    then softmax-normalized across all tokens.
    """
    e = _l2_normalize(np.asarray(embeddings, dtype=float))
    sim = e @ e.T                                  # cosine sim, Eq. 5
    cids = np.asarray(client_ids)
    cross_client = cids[:, None] != cids[None, :]  # exclude same-client tokens
    raw = (sim * cross_client).sum(axis=1)         # Eq. 6
    raw = raw - raw.max()                          # softmax stability
    exp = np.exp(raw)
    return exp / exp.sum()


def elbow_eps(embeddings: np.ndarray, k: int = 4) -> float:
    """DBSCAN epsilon from the elbow of the sorted k-distance curve."""
    from sklearn.neighbors import NearestNeighbors

    x = np.asarray(embeddings, dtype=float)
    k = min(k, len(x) - 1) if len(x) > 1 else 1
    nn = NearestNeighbors(n_neighbors=k + 1).fit(x)
    dists, _ = nn.kneighbors(x)
    kdist = np.sort(dists[:, -1])                  # k-th NN distance, ascending
    # elbow = point of maximum curvature (largest second difference)
    if len(kdist) < 3:
        return float(kdist.mean()) if len(kdist) else 1.0
    second = np.diff(kdist, 2)
    return float(kdist[int(np.argmax(second)) + 1])


def dbscan_filter(
    embeddings: np.ndarray,
    tokens: Sequence[str],
    positions: Sequence[int],
    weights: np.ndarray,
    eps: float | None = None,
    min_samples: int = 2,
    drop_noise: bool = True,
) -> List[str]:
    """Algorithm 2: density-cluster tokens, keep each cluster's max-attention token.

    Per the paper: elbow-detected eps -> DBSCAN -> for each cluster the
    representative is the token with the highest attention weight (lines 9-14) ->
    representatives reordered by original position -> consolidated global prompt.

    `drop_noise=True` realizes the paper's *filtering* intent: DBSCAN noise points
    (label -1) are low-consensus, single-client tokens and are filtered out. With a
    safety fallback so the prompt is never emptied.
    """
    from sklearn.cluster import DBSCAN

    x = np.asarray(embeddings, dtype=float)
    if eps is None or eps <= 0:
        eps = max(elbow_eps(x), 1e-6)
    labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(x)

    chosen = []  # (position, token)
    for cluster in sorted(set(labels)):
        members = np.where(labels == cluster)[0]
        if cluster == -1:
            if not drop_noise:
                for i in members:
                    chosen.append((positions[i], tokens[i]))
            continue
        best = members[int(np.argmax(weights[members]))]   # Algorithm 2 line 12
        chosen.append((positions[best], tokens[best]))

    # safety: if filtering removed everything (no dense cluster found), fall back
    # to the single highest-attention token so we never return an empty prompt.
    if not chosen:
        i = int(np.argmax(weights))
        chosen.append((positions[i], tokens[i]))

    chosen.sort(key=lambda pt: pt[0])                       # reorder by position
    return [tok for _, tok in chosen]


def aggregate(
    client_prompts: Sequence[Sequence[str]],
    embed_fn,
    eps: float | None = None,
    min_samples: int = 2,
    drop_noise: bool = True,
) -> List[str]:
    """End-to-end faithful server step (paper Algorithm 2): client prompts -> global prompt.

    Eq. 3 token embedding -> Eq. 5-6 attention -> elbow eps -> DBSCAN -> max-attention
    representative per cluster -> reorder by position. `embed_fn(token) -> np.ndarray`
    is typically MLMProposer.embed_token; identical tokens are embedded once (cache).
    """
    cache: dict = {}

    def emb_of(tok: str) -> np.ndarray:
        if tok not in cache:
            cache[tok] = embed_fn(tok)
        return cache[tok]

    embeddings, tokens, positions, client_ids = [], [], [], []
    for cid, prompt in enumerate(client_prompts):
        for pos, tok in enumerate(prompt):
            embeddings.append(emb_of(tok))
            tokens.append(tok)
            positions.append(pos)
            client_ids.append(cid)

    emb = np.vstack(embeddings)
    weights = attention_weights(emb, client_ids)
    return dbscan_filter(emb, tokens, positions, weights,
                         eps=eps, min_samples=min_samples, drop_noise=drop_noise)
