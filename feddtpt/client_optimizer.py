"""
FedDTPT client-side prompt optimization -- the paper's Algorithm 1
("Token-level Prompt Optimization with Inference Feedback").

Paper's loop (single-client, federated weighting dropped):

    Initialize:  P <- P_global (a task-based prompt, "carefully designed or straightforward")
    for iteration = 1 .. max_iterations:
        MLM Tuning:        P* <- MLM_API(P, feedback_info)        # propose token edits
        Inference:         predictions <- LLM_Inference_API(P*, x)
        Accuracy:          acc <- calculate_accuracy(predictions, y)
        Feedback fusion:   feedback_info <- (modifications, acc)  # accumulate history
    return P*

The paper's central claim is the *inference feedback loop*: unlike "random prompt
optimization using MLMs", the MLM tuning is conditioned on "comprehensive historical
information" -- the accumulated (modification, accuracy) records.

INTERPRETATION NOTE. A true masked LM (RoBERTa fill-mask) cannot literally read a
textual feedback string and change its predictions. We therefore realize the closed
loop the implementable way, via a persistent `FeedbackMemory` that:
  - excludes tokens already tried at a position (never re-burns a failed edit),
  - targets positions that have not yet converged,
  - re-opens previously-exhausted positions whenever an accepted edit changes the
    surrounding context (fill-mask is context-dependent).
This is the faithful, gradient-free, accuracy-driven loop the paper describes; the
only thing we cannot reproduce verbatim is feeding feedback *text* into a BERT-style
MLM, which the paper's own "MLM API" abstraction leaves under-specified.

`evaluate_fn` (the LLM Inference API + accuracy) and `proposer` (the MLM API) are
injected, so this module is pure Python and unit-testable with fakes -- no torch,
transformers, or Ollama needed to import.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Protocol, Sequence, Set


class Proposer(Protocol):
    def propose(
        self, prompt_tokens: Sequence[str], pos: int, top_k: int, exclude: Optional[Set[str]]
    ) -> List[str]:
        ...


@dataclass
class Modification:
    """One (modification, accuracy) record -- an entry of `feedback_info`."""
    iteration: int
    pos: int
    old: str
    new: str
    acc: float
    delta: float
    accepted: bool

    def as_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass
class FeedbackMemory:
    """The accumulated 'comprehensive historical information' of Algorithm 1."""
    tried: Dict[int, Set[str]] = field(default_factory=dict)
    exhausted: Set[int] = field(default_factory=set)
    log: List[Modification] = field(default_factory=list)

    def text_summary(self, last: int = 8) -> str:
        """Render feedback_info = (modifications, accuracy) as text.

        Available for a generative 'MLM API'; the RoBERTa fill-mask proposer instead
        consumes the structured memory (`tried`/`exhausted`) directly.
        """
        lines = []
        for m in self.log[-last:]:
            mark = "+" if m.accepted else "-"
            lines.append(f"{mark} pos{m.pos}: {m.old!r}->{m.new!r}  acc={m.acc:.3f} (d={m.delta:+.3f})")
        return "\n".join(lines)


@dataclass
class OptimizationResult:
    prompt: List[str]                       # best on the FEEDBACK set (search target)
    best_acc: float
    init_prompt: List[str]
    init_acc: float
    history: List[dict] = field(default_factory=list)
    n_evaluations: int = 0
    n_iterations: int = 0
    converged: bool = False
    # Overfitting guard: best prompt selected on a held-out DEV set.
    dev_prompt: List[str] = field(default_factory=list)
    dev_best_acc: float = 0.0
    init_dev_acc: float = 0.0
    dev_trace: List[dict] = field(default_factory=list)   # feedback-vs-dev at each accept


def optimize(
    evaluate_fn: Callable[[Sequence[str]], float],
    proposer: Proposer,
    init_tokens: Sequence[str],
    top_k: int = 5,
    max_iterations: int = 20,
    dev_eval_fn: Callable[[Sequence[str]], float] | None = None,
    verbose: bool = True,
) -> OptimizationResult:
    """Run Algorithm 1 (single client, no federated weighting).

    Args:
        evaluate_fn:    tokens -> accuracy on the balanced feedback set D_g
                        (the LLM Inference API + calculate_accuracy).
        proposer:       the MLM API; .propose(tokens, pos, top_k, exclude) -> candidates.
        init_tokens:    P_global -- a task-based initial prompt.
        top_k:          candidate edits the MLM proposes per visited position.
        max_iterations: cap on tuning iterations (also stops early on convergence).
    """
    def _log(msg: str):
        if verbose:
            print(msg, flush=True)   # flush so progress is visible in redirected logs

    prompt = list(init_tokens)
    L = len(prompt)

    _log(f"[init] evaluating seed prompt ...")
    acc = evaluate_fn(prompt)          # initial Inference + accuracy
    init_acc = acc
    n_eval = 1
    mem = FeedbackMemory(tried={i: set() for i in range(L)})
    _log(f"[init] acc={acc:.3f}  P={' '.join(prompt)!r}")

    # Overfitting guard: track the best prompt on a held-out dev set.
    init_dev = dev_eval_fn(prompt) if dev_eval_fn else 0.0
    dev_best_acc = init_dev
    dev_prompt = list(prompt)
    dev_trace: List[dict] = []
    if dev_eval_fn:
        _log(f"[init] dev acc={init_dev:.3f}")

    cursor = 0
    it = 0
    while it < max_iterations and len(mem.exhausted) < L:
        # -- pick the next non-exhausted position (feedback-informed targeting) --
        for _ in range(L):
            pos = cursor % L
            cursor += 1
            if pos not in mem.exhausted:
                break
        else:
            break
        it += 1

        # -- MLM Tuning: propose edits, excluding already-tried tokens (feedback) --
        candidates = proposer.propose(prompt, pos, top_k, exclude=mem.tried[pos])
        if not candidates:
            mem.exhausted.add(pos)
            _log(f"[iter {it}/{max_iterations}] pos={pos} no new candidates -> exhausted "
                 f"({len(mem.exhausted)}/{L} positions done)")
            continue
        _log(f"[iter {it}/{max_iterations}] pos={pos} mask={prompt[pos]!r} "
             f"best_acc={acc:.3f} cands={candidates}")

        # -- Inference + accuracy for each candidate; keep the best improvement --
        best_local = None  # (cand, acc, trial)
        for ci, cand in enumerate(candidates, 1):
            trial = list(prompt)
            trial[pos] = cand
            a = evaluate_fn(trial)
            n_eval += 1
            mem.tried[pos].add(cand)
            rec = Modification(it, pos, prompt[pos], cand, a, a - acc, a > acc)
            mem.log.append(rec)
            _log(f"         · cand {ci}/{len(candidates)} {cand!r} acc={a:.3f}"
                 f"{'  <- new best' if a > acc and (best_local is None or a > best_local[1]) else ''}")
            if a > acc and (best_local is None or a > best_local[1]):
                best_local = (cand, a, trial)

        # -- Feedback fusion: accept improving edit; re-open context on change --
        if best_local is not None:
            cand, a, trial = best_local
            prompt, acc = trial, a
            mem.exhausted.clear()      # context changed -> revisit other positions
            if dev_eval_fn is not None:
                dev_acc = dev_eval_fn(prompt)
                dev_trace.append({"iteration": it, "feedback_acc": acc, "dev_acc": dev_acc,
                                  "prompt": " ".join(prompt)})
                if dev_acc > dev_best_acc:
                    dev_best_acc, dev_prompt = dev_acc, list(prompt)
                gap = a - dev_acc
                _log(f"         + accept {cand!r} -> feedback={acc:.3f} dev={dev_acc:.3f}"
                     f"{'  <- new dev best' if dev_acc >= dev_best_acc else ''}"
                     f"{'  [OVERFIT? gap=%.3f]' % gap if gap >= 0.10 else ''}")
            else:
                _log(f"         + accept {cand!r} -> acc={acc:.3f}  P={' '.join(prompt)!r}")
        else:
            mem.exhausted.add(pos)
            _log(f"         (no improvement -> exhausted, {len(mem.exhausted)}/{L} positions done)")

    converged = len(mem.exhausted) >= L
    _log(f"[done] iterations={it} converged={converged} acc={acc:.3f}")

    return OptimizationResult(
        prompt=prompt,
        best_acc=acc,
        init_prompt=list(init_tokens),
        init_acc=init_acc,
        history=[m.as_dict() for m in mem.log],
        n_evaluations=n_eval,
        n_iterations=it,
        converged=converged,
        dev_prompt=dev_prompt,
        dev_best_acc=dev_best_acc,
        init_dev_acc=init_dev,
        dev_trace=dev_trace,
    )
