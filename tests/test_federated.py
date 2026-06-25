"""Federated partitioning + aggregation tests (no model, no network)."""

import numpy as np

from feddtpt.federated import aggregate_prompts, partition_dirichlet, run_federated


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


# -- checkpoint / resume (run_federated round loop; no model, no network) ------
class _GreatGoodProposer:
    """Proposes 'great'/'good' at any position, honoring the exclude memory;
    embed_token gives a deterministic per-token vector for aggregation."""

    def propose(self, prompt_tokens, pos, top_k, exclude=None):
        exclude = exclude or set()
        return [c for c in ("great", "good") if c not in exclude][:top_k]

    def embed_token(self, token):
        return _fake_embed(token)


class _CountingEvaluator:
    """tokens -> accuracy, ignoring the example set (deterministic), counting how
    often accuracy() runs so a resume can be shown to skip already-done work."""

    def __init__(self):
        self.n_acc = 0

    def accuracy(self, prompt_tokens, examples):
        self.n_acc += 1
        score = 0.5
        if "great" in prompt_tokens:
            score += 0.25
        if "good" in prompt_tokens:
            score += 0.25
        return score

    def make_evaluate_fn(self, examples):
        return lambda toks: self.accuracy(toks, examples)


def _two_clients():
    return [[{"label": 1}], [{"label": 0}]]


def _run(rounds, evaluator=None, proposer=None, **kw):
    evaluator = evaluator or _CountingEvaluator()
    proposer = proposer or _GreatGoodProposer()
    return evaluator, run_federated(
        evaluator, proposer, ["a", "b"], _two_clients(), [{"label": 1}],
        rounds=rounds, max_iters=8, aggregator="attention", verbose=False, **kw)


def test_checkpoint_callback_fires_for_baseline_and_each_round():
    calls = []
    _, res = _run(2, on_round_end=lambda idx, p: calls.append((idx, len(p.rounds),
                                                               list(p.global_prompt))))
    assert [c[0] for c in calls] == [0, 1, 2]        # baseline + 2 rounds
    assert [c[1] for c in calls] == [0, 1, 2]        # history grows each call
    assert calls[0][2] == ["a", "b"]                 # round-0 snapshot is the init prompt
    # optimization actually moved the prompt off the init
    assert res.global_prompt != ["a", "b"]
    assert res.rounds[-1]["global_prompt"] == " ".join(res.global_prompt)


def test_resume_matches_uninterrupted_run():
    full_ev, full = _run(2)

    # interrupted after round 1, then resume from that snapshot up to 2 rounds
    _, r1 = _run(1)
    resume_state = {"init_prompt": r1.init_prompt, "init_eval": r1.init_eval,
                    "global_prompt": r1.global_prompt, "rounds": r1.rounds}
    res_ev, resumed = _run(2, resume_state=resume_state)

    assert resumed.rounds == full.rounds            # restored r1 + recomputed r2 == full
    assert resumed.global_prompt == full.global_prompt
    assert resumed.init_eval == full.init_eval
    assert resumed.final_eval == full.final_eval
    # resume skipped the round-0 baseline and round 1: strictly less eval work, but >0
    assert 0 < res_ev.n_acc < full_ev.n_acc
    # DISCRIMINATING: round 2 must start from the CHECKPOINT's global prompt, not the
    # init. local_acc[0] is each client's init accuracy on the round's starting prompt;
    # if resume wrongly restarted from the init prompt this would equal round 1's, not
    # round 2's. (Convergent fakes make the headline asserts above pass either way.)
    r2_start = resumed.rounds[1]["clients"][0]["local_acc"][0]
    assert r2_start == full.rounds[1]["clients"][0]["local_acc"][0]
    assert r2_start != r1.rounds[0]["clients"][0]["local_acc"][0]


def test_resume_extends_rounds():
    # the real use case: a checkpoint with N rounds, resumed with a LARGER --rounds.
    full_ev, full = _run(3)
    _, r1 = _run(1)
    resume_state = {"init_prompt": r1.init_prompt, "init_eval": r1.init_eval,
                    "global_prompt": r1.global_prompt, "rounds": r1.rounds}
    res_ev, resumed = _run(3, resume_state=resume_state)

    # dense round numbering 1..3 -- pins the loop bound range(done+1, rounds+1) against
    # off-by-one (re-running or skipping a round on resume).
    assert [h["round"] for h in resumed.rounds] == [1, 2, 3]
    assert resumed.rounds == full.rounds
    assert resumed.global_prompt == full.global_prompt
    assert 0 < res_ev.n_acc < full_ev.n_acc


def test_resume_is_noop_when_already_complete():
    _, r1 = _run(1)
    resume_state = {"init_prompt": r1.init_prompt, "init_eval": r1.init_eval,
                    "global_prompt": r1.global_prompt, "rounds": r1.rounds}
    noop_ev, out = _run(1, resume_state=resume_state)
    assert out.rounds == r1.rounds
    assert out.global_prompt == r1.global_prompt
    assert noop_ev.n_acc == 0                        # nothing recomputed
