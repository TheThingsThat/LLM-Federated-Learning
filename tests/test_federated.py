"""Federated partitioning + aggregation tests (no model, no network)."""

import numpy as np

from feddtpt.federated import aggregate_prompts, partition_dirichlet


def _fake_embed(token):
    # deterministic pseudo-embedding per token; identical tokens -> identical vec
    rng = np.random.default_rng(abs(hash(token)) % (2**32))
    return rng.standard_normal(16)


def test_partition_covers_all_and_splits():
    exs = [{"sentence": str(i), "label": i % 2} for i in range(40)]
    clients = partition_dirichlet(exs, n_clients=2, alpha=0.3, seed=42)
    assert len(clients) == 2
    # every example assigned exactly once
    total = sum(len(c) for c in clients)
    assert total == 40
    ids = {e["sentence"] for c in clients for e in c}
    assert len(ids) == 40


def test_aggregate_agreement_keeps_token():
    # both clients agree on every position -> aggregate returns that prompt
    p = ["determine", "whether", "the", "tone"]
    out = aggregate_prompts([p, list(p)], _fake_embed)
    assert out == p


def test_dbscan_aggregate_keeps_consensus_drops_noise():
    from feddtpt.server_aggregation import aggregate
    # 5 clients: 4 agree on "great" at pos0, 1 dissents "qqqq"; all agree "film" at pos1
    prompts = [["great", "film"]] * 4 + [["qqqq", "film"]]
    out = aggregate(prompts, _fake_embed, min_samples=2)
    assert "film" in out          # full consensus kept
    assert "great" in out         # majority cluster kept
    assert "qqqq" not in out       # single-client noise filtered out


def test_dbscan_aggregate_never_empty():
    from feddtpt.server_aggregation import aggregate
    # all-different tokens -> all noise -> safety fallback keeps one
    prompts = [["aaaa"], ["bbbb"], ["cccc"]]
    out = aggregate(prompts, _fake_embed, min_samples=2)
    assert len(out) >= 1


def test_aggregate_preserves_length_on_disagreement():
    a = ["determine", "whether", "the", "tone"]
    b = ["consider", "whether", "each", "tone"]
    out = aggregate_prompts([a, b], _fake_embed)
    assert len(out) == 4
    # positions where they agree must be preserved
    assert out[1] == "whether" and out[3] == "tone"
    # disagreed positions resolve to one of the two client tokens
    assert out[0] in ("determine", "consider")
    assert out[2] in ("the", "each")
