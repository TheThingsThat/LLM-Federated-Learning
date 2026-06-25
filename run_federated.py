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
import os
import sys
import tempfile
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
    p.add_argument("--resume", action="store_true",
                   help="continue from an existing --out checkpoint (skips completed rounds)")
    p.add_argument("--mock", action="store_true")
    return p.parse_args()


# -- checkpoint I/O (kept here so federated.run_federated stays I/O-free) ------
# Config keys that do NOT affect the computation, so a mismatch is allowed when
# resuming (out path, parallelism, the target round count, and resume itself).
_RESUME_IGNORE_KEYS = {"out", "concurrency", "rounds", "resume"}


def _result_dict(args, result, client_sizes, llm_calls):
    """The on-disk schema -- identical for per-round checkpoints and the final save."""
    return {
        "config": vars(args),
        "init_prompt": result.init_prompt,
        "final_global_prompt": result.global_prompt,
        "init_eval": result.init_eval,
        "final_eval": result.final_eval,
        "rounds": result.rounds,
        "client_sizes": client_sizes,
        "llm_calls": llm_calls,
    }


def _atomic_write_json(path, obj):
    """Write JSON atomically (temp file + os.replace) so a mid-write kill never
    leaves a half-written, unparseable checkpoint."""
    d = os.path.dirname(os.path.abspath(path)) or "."
    fd, tmp = tempfile.mkstemp(dir=d, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(obj, f, indent=2)
        os.replace(tmp, path)          # atomic on Windows + POSIX
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def _load_resume(args):
    """Load + validate a checkpoint for --resume.

    Returns (resume_state, prior_llm_calls, completed_rounds). Always aborts with a
    clean SystemExit (never a raw traceback) when the checkpoint is missing/corrupt
    or a config change would make continuation meaningless, so we never silently
    splice an incompatible -- or unparseable -- run onto an old checkpoint.
    """
    try:
        with open(args.out) as f:
            prev = json.load(f)
        prev_cfg = prev.get("config", {})
        resume_state = {
            "init_prompt": prev["init_prompt"],
            "init_eval": prev["init_eval"],
            "global_prompt": prev["final_global_prompt"],
            "rounds": prev["rounds"],
        }
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise SystemExit(
            f"[resume] cannot read checkpoint {args.out}: {e!r}. It is missing, corrupt, "
            f"or not a federated result file; match it or pick a fresh --out."
        )

    # Round history must be dense (1..N): we continue from len()+1, so a gappy or
    # reordered list would mislabel/collide round numbers.
    nums = [r.get("round") for r in resume_state["rounds"]]
    if nums != list(range(1, len(nums) + 1)):
        raise SystemExit(
            f"[resume] checkpoint {args.out} has non-contiguous round numbers {nums}; "
            f"refusing to resume an inconsistent history."
        )

    # Compare only keys present in BOTH configs (minus result-irrelevant ones). A
    # checkpoint that predates a flag (older schema, e.g. no 'aggregator') still
    # resumes; a genuinely changed value (seed, task, clients, model, ...) aborts.
    # One-sided keys are surfaced as a note, not a fatal -- drift stays visible
    # without false aborts. Using set-intersection also avoids .get()'s None for an
    # absent key colliding with a legitimately-None value (e.g. --model default).
    cur_cfg = vars(args)
    shared = (set(prev_cfg) & set(cur_cfg)) - _RESUME_IGNORE_KEYS
    mismatches = [(k, prev_cfg[k], cur_cfg[k]) for k in sorted(shared) if prev_cfg[k] != cur_cfg[k]]
    if mismatches:
        detail = "; ".join(f"{k}: checkpoint={pv!r} now={cv!r}" for k, pv, cv in mismatches)
        raise SystemExit(
            f"[resume] config mismatch vs {args.out}: {detail}\n"
            f"Refusing to resume an incompatible run. Match the flags, or pick a fresh --out."
        )
    only_prev = sorted((set(prev_cfg) - set(cur_cfg)) - _RESUME_IGNORE_KEYS)
    only_cur = sorted((set(cur_cfg) - set(prev_cfg)) - _RESUME_IGNORE_KEYS)
    if only_prev or only_cur:
        print(f"[resume] note: config keys only in checkpoint={only_prev}, only in this "
              f"run={only_cur} (tolerated; current values used).")

    return resume_state, prev.get("llm_calls", 0), len(resume_state["rounds"])


def main():
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except AttributeError:
        pass
    args = parse_args()
    t0 = time.time()

    # -- resume bookkeeping (validate the checkpoint before any expensive setup) --
    resume_state, base_calls = None, 0
    if args.resume:
        if os.path.exists(args.out):
            resume_state, base_calls, completed = _load_resume(args)
            print(f"[resume] {args.out}: {completed} completed round(s), "
                  f"prior llm_calls={base_calls}, target rounds={args.rounds}.")
            if completed >= args.rounds:
                rl = resume_state["rounds"]
                fe = rl[-1]["global_eval_acc"] if rl else resume_state["init_eval"]
                print("\n" + "=" * 64)
                print(f"Init global prompt : {' '.join(resume_state['init_prompt'])!r}")
                print(f"Final global prompt: {' '.join(resume_state['global_prompt'])!r}")
                print(f"Global eval acc    : {resume_state['init_eval']:.3f} (round 0) "
                      f"-> {fe:.3f} (round {completed})")
                print("Per-round global eval:",
                      " -> ".join(f"{rd['global_eval_acc']:.3f}" for rd in rl))
                print(f"[resume] checkpoint already at/over target ({completed}>={args.rounds}); "
                      f"nothing to do -> {args.out}")
                return
        else:
            print(f"[resume] no checkpoint at {args.out}; starting fresh.")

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
    # Guard against splicing onto a different start: a stale checkpoint or a changed
    # environment (e.g. MLM-derived init prompt) can match all flags yet differ here.
    if resume_state is not None and list(resume_state["init_prompt"]) != list(init_global):
        raise SystemExit(
            f"[resume] checkpoint init_prompt {resume_state['init_prompt']} != recomputed "
            f"{list(init_global)}. The seed/init prompt or environment changed; refusing to "
            f"splice new rounds onto a different starting prompt."
        )

    llm = BlackBoxLLM(model=args.model, provider=args.provider,
                      mock=(True if args.mock else None), max_tokens=args.max_tokens)
    concurrency = args.concurrency if args.concurrency else (4 if args.provider == "navigator" else 1)
    print(f"  LLM: provider={args.provider} model={llm.model} concurrency={concurrency}")
    evaluator = TaskEvaluator(task, llm, concurrency=concurrency, bare=args.bare)

    client_sizes = [len(c) for c in clients]

    def checkpoint(round_idx, partial):
        total_calls = base_calls + llm.n_calls
        _atomic_write_json(args.out, _result_dict(args, partial, client_sizes, total_calls))
        print(f"  [checkpoint] round {round_idx} saved -> {args.out} "
              f"({len(partial.rounds)} round(s) done, llm_calls={total_calls})", flush=True)

    print(f"\nRunning {args.rounds} federated rounds over {args.clients} clients ...")
    print(f"  aggregator={args.aggregator} (min_samples={args.min_samples})")
    if resume_state is not None:
        print(f"  [resume] continuing from round {len(resume_state['rounds']) + 1}")
    result = run_federated(
        evaluator, proposer, init_global, clients, eval_set,
        rounds=args.rounds, top_k=args.top_k, max_iters=args.max_iters,
        shared_dg=dg if args.dg_size else None,
        aggregator=args.aggregator, min_samples=args.min_samples, verbose=True,
        on_round_end=checkpoint, resume_state=resume_state,
    )

    print("\n" + "=" * 64)
    print(f"Init global prompt : {' '.join(result.init_prompt)!r}")
    print(f"Final global prompt: {' '.join(result.global_prompt)!r}")
    print(f"Global eval acc    : {result.init_eval:.3f} (round 0) -> {result.final_eval:.3f} (round {args.rounds})")
    print("Per-round global eval:", " -> ".join(f"{rd['global_eval_acc']:.3f}" for rd in result.rounds))
    total_calls = base_calls + llm.n_calls
    print(f"LLM calls: {total_calls} (this run: {llm.n_calls})   time: {time.time()-t0:.0f}s")

    _atomic_write_json(args.out, _result_dict(args, result, client_sizes, total_calls))
    print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
