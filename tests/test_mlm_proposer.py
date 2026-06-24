"""
MLM proposer tests. These load roberta-base (downloaded on first run) and are
skipped automatically if transformers/torch are unavailable.
"""

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from feddtpt.mlm_proposer import MLMProposer  # noqa: E402


@pytest.fixture(scope="module")
def proposer():
    return MLMProposer("roberta-base")


def test_propose_returns_plausible_tokens(proposer):
    prompt = ["this", "movie", "was", "really", "good"]
    cands = proposer.propose(prompt, pos=4, top_k=5)
    assert 1 <= len(cands) <= 5
    assert all(c.isalpha() for c in cands)
    assert "good" not in cands          # current token excluded
    assert len(set(cands)) == len(cands)  # deduped


def test_seed_prompt_length(proposer):
    assert len(proposer.seed_prompt(4, strategy="neutral")) == 4
    mlm_seed = proposer.seed_prompt(4, strategy="mlm")
    assert len(mlm_seed) == 4
    assert all(t.isalpha() for t in mlm_seed)


def test_embed_token_shape(proposer):
    v1 = proposer.embed_token("great")
    v2 = proposer.embed_token("terrible")
    assert v1.shape == v2.shape
    assert v1.ndim == 1 and v1.shape[0] == 768  # roberta-base hidden size
