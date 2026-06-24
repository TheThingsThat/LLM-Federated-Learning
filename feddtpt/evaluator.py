"""
TaskEvaluator -- ties a GlueTask to a BlackBoxLLM and turns a labelled set into
the optimizer's `tokens -> accuracy` feedback signal.

Supports concurrent inference (`concurrency > 1`), which is a big win for the
NaviGator API since per-example calls can run in parallel; for local Ollama the
model is serialized anyway, so concurrency defaults to 1 there.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Iterable, List, Sequence

from .tasks import GlueTask


class TaskEvaluator:
    def __init__(self, task: GlueTask, llm, concurrency: int = 1, bare: bool = False):
        self.task = task
        self.llm = llm
        self.concurrency = max(1, concurrency)
        self.bare = bare

    def _predict_one(self, prompt_tokens: Sequence[str], ex: dict):
        text = self.llm.complete(self.task.build_prompt(prompt_tokens, ex, bare=self.bare))
        return self.task.parse(text)

    def accuracy(self, prompt_tokens: Sequence[str], examples: Iterable[dict]) -> float:
        examples = list(examples)
        if not examples:
            return 0.0
        if self.concurrency == 1:
            preds = [self._predict_one(prompt_tokens, ex) for ex in examples]
        else:
            with ThreadPoolExecutor(max_workers=self.concurrency) as exe:
                preds: List = list(exe.map(lambda ex: self._predict_one(prompt_tokens, ex), examples))
        correct = sum(1 for ex, p in zip(examples, preds) if p == ex["label"])
        return correct / len(examples)

    def make_evaluate_fn(self, examples: Iterable[dict]):
        examples = list(examples)
        return lambda prompt_tokens: self.accuracy(prompt_tokens, examples)
