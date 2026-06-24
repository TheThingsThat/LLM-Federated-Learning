"""
GLUE / SST-2 data loading and k-shot sampling.

Produces three balanced splits (each a list of {"sentence", "label"} dicts):
  - train     : the k-shot demonstration pool (kept small; not heavily used by
                the greedy optimizer but available for few-shot templating).
  - feedback  : the balanced set the optimizer scores every candidate against
                (the paper's balanced D_g that stabilises accuracy under non-iid).
  - eval      : a held-out set used only for final baseline-vs-optimized reporting.

Sizes are deliberately small to bound the number of black-box LLM queries.
`datasets` is imported lazily so importing this module is cheap.
"""

from __future__ import annotations

import random
from typing import Dict, List, Tuple

Example = Dict[str, object]

# P_global initialization for the single-client setting: the paper seeds the prompt
# from the task, "carefully designed or straightforward". This is the straightforward
# task-based prompt for SST-2 sentiment classification.
SST2_TASK_PROMPT = "classify the sentiment of this movie review as positive or negative"


def _balanced_sample(pool: List[Example], n: int, rng: random.Random) -> List[Example]:
    """Take n examples with a 50/50 label balance (best effort)."""
    pos = [e for e in pool if e["label"] == 1]
    neg = [e for e in pool if e["label"] == 0]
    rng.shuffle(pos)
    rng.shuffle(neg)
    half = n // 2
    chosen = pos[:half] + neg[: n - half]
    rng.shuffle(chosen)
    return chosen


def build_splits(
    shots: int = 16,
    feedback_size: int = 24,
    eval_size: int = 48,
    seed: int = 42,
) -> Tuple[List[Example], List[Example], List[Example]]:
    from datasets import load_dataset

    # The legacy "glue" loader script is incompatible with recent datasets/
    # huggingface_hub; the canonical GLUE repo id is "nyu-mll/glue".
    ds = load_dataset("nyu-mll/glue", "sst2")
    rng = random.Random(seed)

    train_pool = [
        {"sentence": r["sentence"].strip(), "label": int(r["label"])}
        for r in ds["train"]
        if r["label"] in (0, 1)
    ]
    val_pool = [
        {"sentence": r["sentence"].strip(), "label": int(r["label"])}
        for r in ds["validation"]
        if r["label"] in (0, 1)
    ]

    rng.shuffle(train_pool)
    # Disjoint train (k-shot) and feedback sets drawn from the train split.
    train = _balanced_sample(train_pool, shots, rng)
    used = {e["sentence"] for e in train}
    remaining = [e for e in train_pool if e["sentence"] not in used]
    feedback = _balanced_sample(remaining, feedback_size, rng)

    eval_set = _balanced_sample(val_pool, eval_size, rng)
    return train, feedback, eval_set
