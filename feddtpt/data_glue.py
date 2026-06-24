"""
Generic GLUE k-shot loader (works for any binary GlueTask).

Same protocol as the paper / data_sst2: k-shot train + a balanced feedback set
sampled from the original train split, and a held-out eval set taken from the
original validation split (GLUE test labels are hidden).
"""

from __future__ import annotations

import random
from typing import Dict, List, Tuple

from .tasks import GlueTask

Example = Dict[str, object]


def _balanced_sample(pool: List[Example], n: int, rng: random.Random) -> List[Example]:
    pos = [e for e in pool if e["label"] == 1]
    neg = [e for e in pool if e["label"] == 0]
    rng.shuffle(pos)
    rng.shuffle(neg)
    half = n // 2
    chosen = pos[:half] + neg[: n - half]
    rng.shuffle(chosen)
    return chosen


def build_splits(
    task: GlueTask,
    shots: int = 16,
    feedback_size: int = 24,
    dev_size: int = 0,
    eval_size: int = 48,
    seed: int = 42,
) -> Tuple[List[Example], List[Example], List[Example], List[Example]]:
    """Returns (train, feedback, dev, eval).

    train/feedback/dev are disjoint balanced samples from the original train split;
    eval comes from the original validation split (truly held out from optimization).
    `dev` is the overfitting-guard set used for model selection; empty if dev_size=0.
    """
    from datasets import load_dataset

    ds = load_dataset("nyu-mll/glue", task.config)
    # Independent RNG streams: the eval set must depend ONLY on (seed, eval_size),
    # not on feedback/dev/pool sizes, so baselines stay comparable across configs.
    split_rng = random.Random(seed)
    eval_rng = random.Random(seed ^ 0x5EED)

    def rows(split: str) -> List[Example]:
        out = []
        for r in ds[split]:
            if r["label"] in (0, 1):
                ex = {f: str(r[f]).strip() for f in task.fields}
                ex["label"] = int(r["label"])
                out.append(ex)
        return out

    train_pool = rows("train")
    val_pool = rows("validation")
    split_rng.shuffle(train_pool)

    def key(ex: Example):
        return tuple(ex[f] for f in task.fields)

    def take(pool, n, used):
        avail = [e for e in pool if key(e) not in used]
        chosen = _balanced_sample(avail, n, split_rng)
        used.update(key(e) for e in chosen)
        return chosen

    used: set = set()
    train = take(train_pool, shots, used)
    feedback = take(train_pool, feedback_size, used)
    dev = take(train_pool, dev_size, used) if dev_size else []

    eval_set = _balanced_sample(val_pool, eval_size, eval_rng)
    return train, feedback, dev, eval_set
