"""
Tests for the FedDTPT client optimizer (Algorithm 1, inference-feedback loop).

Uses a deterministic fake LLM and fake MLM proposer -- NO torch, transformers,
or Ollama, and zero phi4 queries. Verifies: improving edits are accepted, the
feedback memory prevents re-trying tokens, positions exhaust and the loop
converges, accuracy is monotonic, and re-opening on context change works.
"""

import pytest

from feddtpt.client_optimizer import optimize


class FakeProposer:
    """Offers a fixed candidate list, honoring the `exclude` feedback memory."""

    def __init__(self, candidates):
        self.candidates = candidates
        self.exclude_seen = []  # records the exclude sets it was called with

    def propose(self, prompt_tokens, pos, top_k, exclude=None):
        exclude = exclude or set()
        self.exclude_seen.append(set(exclude))
        avail = [c for c in self.candidates if c not in exclude]
        return avail[:top_k]


def make_eval_fn(target="great", base=0.40, bonus=0.40):
    """Accuracy rises by `bonus` once `target` appears anywhere in the prompt."""
    def evaluate_fn(prompt_tokens):
        return base + (bonus if target in prompt_tokens else 0.0)
    return evaluate_fn


def test_accepts_improving_token_and_converges():
    evaluate_fn = make_eval_fn(target="great")
    proposer = FakeProposer(["bad", "great", "meh"])
    init = ["the", "the", "the"]

    result = optimize(evaluate_fn, proposer, init, top_k=3, max_iterations=20, verbose=False)

    assert "great" in result.prompt
    assert result.best_acc == 0.80 > result.init_acc
    assert result.converged                      # no more improvements possible
    assert any(h["accepted"] for h in result.history)
    best_seen = [h["best_acc"] if "best_acc" in h else h["acc"] for h in result.history]
    # accuracy of accepted edits never decreases
    accepted_accs = [h["acc"] for h in result.history if h["accepted"]]
    assert accepted_accs == sorted(accepted_accs)


def test_no_improvement_converges_unchanged():
    evaluate_fn = make_eval_fn(target="unobtainable")  # nothing ever improves
    proposer = FakeProposer(["alpha", "beta", "gamma"])
    init = ["x", "y"]

    result = optimize(evaluate_fn, proposer, init, top_k=3, max_iterations=20, verbose=False)

    # prompt unchanged, loop converged (all positions exhausted), nothing accepted
    assert result.prompt == init
    assert result.converged
    assert not any(h["accepted"] for h in result.history)


def test_no_infinite_loop_when_no_candidates():
    evaluate_fn = make_eval_fn()
    proposer = FakeProposer([])  # MLM proposes nothing
    result = optimize(evaluate_fn, proposer, ["a", "b"], top_k=3, max_iterations=50, verbose=False)
    assert result.converged
    assert result.prompt == ["a", "b"]


def test_reopens_positions_after_accepted_edit():
    # target needs TWO tokens set; improving one must re-open the other position
    def evaluate_fn(prompt_tokens):
        score = 0.3
        if "good" in prompt_tokens:
            score += 0.3
        if "film" in prompt_tokens:
            score += 0.3
        return score

    proposer = FakeProposer(["good", "film", "x"])
    result = optimize(evaluate_fn, proposer, ["a", "b"], top_k=3, max_iterations=20, verbose=False)
    assert "good" in result.prompt and "film" in result.prompt
    assert result.best_acc == pytest.approx(0.9)
    # after both edits land, positions get revisited -> feedback memory supplies
    # non-empty exclude sets (already-tried tokens are not re-burned)
    assert any(len(s) > 0 for s in proposer.exclude_seen)
