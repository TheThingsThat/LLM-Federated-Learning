"""
FedDTPT federated orchestration (server + rounds) -- single-machine simulation.

Per round (paper's Figure 1 loop):
  1. Server broadcasts the global prompt to every client.
  2. Each client runs Algorithm 1 (token-level + inference feedback) on its OWN
     non-iid data, starting from the global prompt.
  3. Clients send their optimized prompts to the server.
  4. Server aggregates them into a new global prompt (attention, Eq. 5-6).
  5. Repeat for R rounds.

Aggregation note. The paper uses attention + DBSCAN token clustering, designed for
~10 clients where density/majority is meaningful and prompts may be unaligned. With
a few *position-aligned* clients (all start from the same global prompt and do
position-preserving edits), we apply the same semantic-similarity attention
PER POSITION: keep the client token with the highest cross-client attention weight.
This preserves prompt structure and avoids DBSCAN collapsing repeated tokens across
positions. `server_aggregation.aggregate()` (full DBSCAN) remains available for the
many-client / unaligned case.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable, List, Sequence

import numpy as np

from .client_optimizer import optimize
from .server_aggregation import aggregate as dbscan_aggregate
from .server_aggregation import attention_weights


# -- data partitioning --------------------------------------------------------
def partition_dirichlet(examples: Sequence[dict], n_clients: int, alpha: float = 0.3,
                        seed: int = 42) -> List[List[dict]]:
    """Split examples across clients with a Dirichlet(alpha) label distribution.

    Small alpha (e.g. 0.1-0.3) -> strongly non-iid (clients skew toward different
    classes); large alpha -> near-iid. Matches the paper's Dirichlet non-iid setup.
    """
    rng = np.random.default_rng(seed)
    by_label: dict = {}
    for ex in examples:
        by_label.setdefault(ex["label"], []).append(ex)

    clients: List[List[dict]] = [[] for _ in range(n_clients)]
    for label, items in by_label.items():
        items = list(items)
        rng.shuffle(items)
        props = rng.dirichlet([alpha] * n_clients)
        cuts = (np.cumsum(props) * len(items)).astype(int)[:-1]
        for c, chunk in enumerate(np.split(np.array(items, dtype=object), cuts)):
            clients[c].extend(list(chunk))

    r = random.Random(seed)
    for c in clients:
        r.shuffle(c)
    return clients


# -- server aggregation (position-wise attention, Eq. 5-6) --------------------
def aggregate_prompts(client_prompts: Sequence[Sequence[str]], embed_fn) -> List[str]:
    """Aggregate position-aligned client prompts via cross-client attention.

    For each position, choose the client token with the highest attention weight
    (semantic centrality across clients). Returns a prompt of the same length.
    """
    lengths = {len(p) for p in client_prompts}
    if len(lengths) != 1:
        # fall back to the modal length by truncating (clients should be aligned)
        L = min(lengths)
        client_prompts = [list(p)[:L] for p in client_prompts]
    L = len(client_prompts[0])

    emb, toks, poss, cids = [], [], [], []
    for cid, p in enumerate(client_prompts):
        for pos, t in enumerate(p):
            emb.append(embed_fn(t))
            toks.append(t)
            poss.append(pos)
            cids.append(cid)
    weights = attention_weights(np.vstack(emb), cids)

    global_prompt = []
    for pos in range(L):
        idxs = [i for i in range(len(toks)) if poss[i] == pos]
        best = max(idxs, key=lambda i: weights[i])
        global_prompt.append(toks[best])
    return global_prompt


# -- federated round loop -----------------------------------------------------
@dataclass
class FederatedResult:
    init_prompt: List[str]
    global_prompt: List[str]
    init_eval: float
    final_eval: float
    rounds: List[dict] = field(default_factory=list)


def run_federated(
    evaluator,                       # TaskEvaluator (held-out + per-client accuracy)
    proposer,                        # MLMProposer (propose + embed_token)
    init_global: Sequence[str],
    client_feedback_sets: Sequence[Sequence[dict]],
    eval_set: Sequence[dict],
    rounds: int = 3,
    top_k: int = 5,
    max_iters: int = 12,
    shared_dg: Sequence[dict] | None = None,
    aggregator: str = "dbscan",
    min_samples: int = 2,
    verbose: bool = True,
    on_round_end: Callable[[int, "FederatedResult"], None] | None = None,
    resume_state: dict | None = None,
) -> FederatedResult:
    """Run R federated rounds; optionally checkpoint and/or resume.

    on_round_end(round_index, partial_result): called after the baseline eval
        (round_index=0) and after each completed round with a FederatedResult
        snapshot. The caller persists it (run_federated stays I/O-free).
    resume_state: a dict {init_prompt, init_eval, global_prompt, rounds} from a
        prior checkpoint. When given, the round-0 baseline is NOT recomputed and
        the loop continues from the first not-yet-completed round. A resume whose
        completed rounds already reach `rounds` is a no-op (returns the restored
        result), so resuming is idempotent.
    """
    def log(msg):
        if verbose:
            print(msg, flush=True)

    def server_aggregate(client_prompts):
        if aggregator == "dbscan":
            # paper-faithful Algorithm 2 (attention + elbow + DBSCAN)
            g = dbscan_aggregate(client_prompts, proposer.embed_token, min_samples=min_samples)
            if g:  # safety: never let filtering empty the prompt
                return g
            log("         [aggregate] DBSCAN emptied prompt -> falling back to attention")
        return aggregate_prompts(client_prompts, proposer.embed_token)

    def snapshot(global_prompt, init_prompt, init_eval, history):
        return FederatedResult(
            init_prompt=list(init_prompt),
            global_prompt=list(global_prompt),
            init_eval=init_eval,
            final_eval=history[-1]["global_eval_acc"] if history else init_eval,
            rounds=[dict(h) for h in history],
        )

    if resume_state:
        init_prompt = list(resume_state["init_prompt"])
        init_eval = resume_state["init_eval"]
        global_prompt = list(resume_state["global_prompt"])
        history = [dict(h) for h in resume_state["rounds"]]
        done = len(history)
        restored = history[-1]["global_eval_acc"] if history else init_eval
        log(f"[resume] restored {done} completed round(s); "
            f"global eval acc = {restored:.3f}  P={' '.join(global_prompt)!r}")
    else:
        init_prompt = list(init_global)
        global_prompt = list(init_global)
        init_eval = evaluator.accuracy(global_prompt, eval_set)
        history = []
        done = 0
        log(f"[round 0] global eval acc = {init_eval:.3f}  P={' '.join(global_prompt)!r}")
        if on_round_end:
            on_round_end(0, snapshot(global_prompt, init_prompt, init_eval, history))

    for r in range(done + 1, rounds + 1):
        client_prompts, client_info = [], []
        for cid, fb in enumerate(client_feedback_sets):
            # client accuracy signal = its non-iid data (+ shared balanced D_g)
            acc_set = list(fb) + (list(shared_dg) if shared_dg else [])
            eval_fn = evaluator.make_evaluate_fn(acc_set)
            res = optimize(eval_fn, proposer, global_prompt, top_k=top_k,
                           max_iterations=max_iters, verbose=False)
            client_prompts.append(res.prompt)
            client_info.append({"client": cid, "n_local": len(fb),
                                 "local_acc": [round(res.init_acc, 3), round(res.best_acc, 3)],
                                 "prompt": " ".join(res.prompt)})
            log(f"[round {r}] client {cid}: local acc {res.init_acc:.3f}->{res.best_acc:.3f}  "
                f"P={' '.join(res.prompt)!r}")

        global_prompt = server_aggregate(client_prompts)
        acc = evaluator.accuracy(global_prompt, eval_set)
        log(f"[round {r}] AGGREGATED ({aggregator}, {len(global_prompt)} tok) "
            f"global eval acc = {acc:.3f}  P={' '.join(global_prompt)!r}")
        history.append({"round": r, "global_prompt": " ".join(global_prompt),
                        "global_eval_acc": acc, "clients": client_info})
        if on_round_end:
            on_round_end(r, snapshot(global_prompt, init_prompt, init_eval, history))

    return FederatedResult(
        init_prompt=list(init_prompt),
        global_prompt=global_prompt,
        init_eval=init_eval,
        final_eval=history[-1]["global_eval_acc"] if history else init_eval,
        rounds=history,
    )
