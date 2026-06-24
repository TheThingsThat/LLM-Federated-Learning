"""
FedDTPT federated run (single-machine simulation, server side, NO real network).

Partitions a task's data across N clients (Dirichlet non-iid), runs R federated
rounds of {local Algorithm-1 optimization -> server attention aggregation}, and
reports the global prompt's held-out accuracy each round.

Example (2-client SST-2, bare prompt, Llama-3.1-8B):
    python -u run_federated.py --task sst2 --provider navigator \
        --model llama-3.1-8b-instruct --mlm-model roberta-large --bare \
        --seed-prompt "determine whether the tone of the following text is positive and negative" \
        --clients 2 --alpha 0.3 --rounds 3 \
        --feedback-pool 80 --dg-size 24 --eval-size 200 \
        --top-k 5 --max-iters 12 --concurrency 4
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from feddtpt.black_box_llm import BlackBoxLLM
from feddtpt.data_glue import build_splits
from feddtpt.evaluator import TaskEvaluator
from feddtpt.federated import partition_dirichlet, run_federated
from feddtpt.mlm_proposer import MLMProposer
from feddtpt.tasks import TASKS


def parse_args():
    p = argparse.ArgumentParser(description="FedDTPT federated (multi-client) run")
    p.add_argument("--task", choices=sorted(TASKS), default="sst2")
    p.add_argument("--provider", choices=["ollama", "navigator"], default="navigator")
    p.add_argument("--model", default=None)
    p.add_argument("--mlm-model", default="roberta-large")
    p.add_argument("--max-tokens", type=int, default=16)
    # federated
    p.add_argument("--clients", type=int, default=2)
    p.add_argument("--alpha", type=float, default=0.3, help="Dirichlet non-iid concentration")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--aggregator", choices=["dbscan", "attention"], default="dbscan",
                   help="server aggregation: paper-faithful DBSCAN (Alg 2) or per-position attention")
    p.add_argument("--min-samples", type=int, default=2, help="DBSCAN min_samples")
    # data
    p.add_argument("--shots", type=int, default=16)
    p.add_argument("--feedback-pool", type=int, default=80, help="pool partitioned across clients")
    p.add_argument("--dg-size", type=int, default=24, help="shared balanced public set D_g (0=off)")
    p.add_argument("--eval-size", type=int, default=200)
    # optimization
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--max-iters", type=int, default=12, help="local iterations per client per round")
    p.add_argument("--concurrency", type=int, default=None)
    # prompt / template
    p.add_argument("--init", choices=["task", "mlm", "neutral"], default="task")
    p.add_argument("--seed-prompt", default=None)
    p.add_argument("--bare", action="store_true")
    p.add_argument("--prompt-len", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="federated_result.json")
    p.add_argument("--mock", action="store_true")
    return p.parse_args()


def main():
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except AttributeError:
        pass
    args = parse_args()
    t0 = time.time()

    task = TASKS[args.task]
    print(f"Loading {task.name.upper()} (verbalizer {task.words}) ...")
    # reuse build_splits: `feedback` = the pool to partition, `dev` = shared D_g.
    _, pool, dg, eval_set = build_splits(
        task, shots=args.shots, feedback_size=args.feedback_pool,
        dev_size=args.dg_size, eval_size=args.eval_size, seed=args.seed,
    )
    clients = partition_dirichlet(pool, args.clients, alpha=args.alpha, seed=args.seed)
    print(f"  pool={len(pool)} -> clients {[len(c) for c in clients]} "
          f"(Dirichlet alpha={args.alpha}) | D_g={len(dg)} | eval={len(eval_set)}")
    for cid, c in enumerate(clients):
        n1 = sum(1 for e in c if e["label"] == 1)
        print(f"    client {cid}: {len(c)} ex  (class1={n1}, class0={len(c)-n1})")

    print(f"Loading MLM proposer ({args.mlm_model}) ...")
    proposer = MLMProposer(args.mlm_model)
    if args.seed_prompt:
        init_global = args.seed_prompt.split()
    elif args.init == "task":
        init_global = task.init_prompt.split()
    else:
        init_global = proposer.seed_prompt(args.prompt_len, strategy=args.init)
    print(f"  global P_init ({'BARE' if args.bare else 'scaffolded'}): "
          f"{' '.join(init_global)!r} [{len(init_global)} tokens]")

    llm = BlackBoxLLM(model=args.model, provider=args.provider,
                      mock=(True if args.mock else None), max_tokens=args.max_tokens)
    concurrency = args.concurrency if args.concurrency else (4 if args.provider == "navigator" else 1)
    print(f"  LLM: provider={args.provider} model={llm.model} concurrency={concurrency}")
    evaluator = TaskEvaluator(task, llm, concurrency=concurrency, bare=args.bare)

    print(f"\nRunning {args.rounds} federated rounds over {args.clients} clients ...")
    print(f"  aggregator={args.aggregator} (min_samples={args.min_samples})")
    result = run_federated(
        evaluator, proposer, init_global, clients, eval_set,
        rounds=args.rounds, top_k=args.top_k, max_iters=args.max_iters,
        shared_dg=dg if args.dg_size else None,
        aggregator=args.aggregator, min_samples=args.min_samples, verbose=True,
    )

    print("\n" + "=" * 64)
    print(f"Init global prompt : {' '.join(result.init_prompt)!r}")
    print(f"Final global prompt: {' '.join(result.global_prompt)!r}")
    print(f"Global eval acc    : {result.init_eval:.3f} (round 0) -> {result.final_eval:.3f} (round {args.rounds})")
    print("Per-round global eval:", " -> ".join(f"{rd['global_eval_acc']:.3f}" for rd in result.rounds))
    print(f"LLM calls: {llm.n_calls}   time: {time.time()-t0:.0f}s")

    with open(args.out, "w") as f:
        json.dump({
            "config": vars(args),
            "init_prompt": result.init_prompt,
            "final_global_prompt": result.global_prompt,
            "init_eval": result.init_eval,
            "final_eval": result.final_eval,
            "rounds": result.rounds,
            "client_sizes": [len(c) for c in clients],
            "llm_calls": llm.n_calls,
        }, f, indent=2)
    print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
