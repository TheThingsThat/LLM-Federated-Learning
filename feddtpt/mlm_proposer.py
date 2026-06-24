"""
Masked-language-model proposer (the paper's "MLM API").

Two roles:
  1. propose(): given the current discrete prompt with one position masked, ask
     RoBERTa fill-mask for the top-k semantically plausible replacement tokens.
     This is the candidate *neighborhood* that the accuracy feedback loop then
     searches -- far smaller and more meaningful than the full vocabulary.
  2. embed_token(): map a token to a fixed-dim embedding (mean-pooled RoBERTa
     hidden states). Used by the server aggregation step (next milestone) for
     semantic-similarity attention and DBSCAN clustering.

torch/transformers are imported lazily inside __init__ so that modules which
don't need the MLM (e.g. the unit-tested optimizer) stay import-light.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Set

import numpy as np


class MLMProposer:
    def __init__(self, model_name: str = "roberta-base", device: str = "cpu"):
        import torch
        from transformers import AutoModel, AutoTokenizer, pipeline

        self._torch = torch
        self.model_name = model_name
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.mask_token = self.tokenizer.mask_token  # '<mask>' for RoBERTa
        self.fill = pipeline("fill-mask", model=model_name, tokenizer=self.tokenizer, device=-1)
        # Separate encoder for embeddings (mean-pooled hidden states).
        self.encoder = AutoModel.from_pretrained(model_name).eval()

    # -- candidate proposal ---------------------------------------------------
    def propose(
        self,
        prompt_tokens: Sequence[str],
        pos: int,
        top_k: int = 5,
        exclude: Optional[Set[str]] = None,
    ) -> List[str]:
        """Top-k replacement tokens for position `pos`, conditioned on the rest.

        `exclude` is the feedback memory of already-tried tokens at this position;
        skipping them is how the MLM tuning consumes accumulated history (so a failed
        edit is never re-burned), realizing the paper's inference feedback loop.
        """
        current = prompt_tokens[pos].lower() if prompt_tokens[pos] else ""
        exclude = {t.lower() for t in exclude} if exclude else set()
        masked = list(prompt_tokens)
        masked[pos] = self.mask_token
        text = " ".join(t for t in masked if t)

        # ask for extra so we still have >= top_k survivors after filtering
        raw = self.fill(text, top_k=max(top_k * 6, top_k + 10))
        if raw and isinstance(raw[0], list):  # multi-mask guard
            raw = raw[0]

        out, seen = [], set()
        for cand in raw:
            tok = cand["token_str"].strip().lower()
            if not tok.isalpha() or len(tok) < 2:
                continue
            if tok == current or tok in seen or tok in exclude:
                continue
            seen.add(tok)
            out.append(tok)
            if len(out) >= top_k:
                break
        return out

    # -- prompt initialization ------------------------------------------------
    def seed_prompt(self, length: int, strategy: str = "mlm") -> List[str]:
        """Initial discrete prompt of `length` tokens.

        'neutral' -> repeated filler word.
        'mlm'     -> grow a plausible phrase left-to-right via fill-mask.
        """
        if strategy == "neutral":
            return ["the"] * length

        tokens: List[str] = []
        for _ in range(length):
            text = " ".join(tokens + [self.mask_token]) if tokens else self.mask_token
            raw = self.fill(text, top_k=8)
            if raw and isinstance(raw[0], list):
                raw = raw[0]
            pick = "the"
            for cand in raw:
                tok = cand["token_str"].strip().lower()
                if tok.isalpha() and len(tok) >= 2 and (not tokens or tok != tokens[-1]):
                    pick = tok
                    break
            tokens.append(pick)
        return tokens

    # -- embeddings (for the server step) -------------------------------------
    def embed_token(self, token: str) -> np.ndarray:
        """Mean-pooled RoBERTa hidden state for a token (excludes special tokens)."""
        torch = self._torch
        enc = self.tokenizer(token, return_tensors="pt")
        with torch.no_grad():
            out = self.encoder(**enc)
        hidden = out.last_hidden_state[0]              # (seq_len, dim)
        mask = enc["attention_mask"][0].bool()
        # drop the first/last special tokens (<s>, </s>)
        keep = mask.clone()
        idx = mask.nonzero(as_tuple=True)[0]
        if len(idx) > 2:
            keep[idx[0]] = False
            keep[idx[-1]] = False
        vec = hidden[keep].mean(dim=0)
        return vec.cpu().numpy()
