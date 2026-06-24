"""
FedDTPT single-client discrete prompt optimization on GLUE/SST-2.

Pipeline:
    load SST-2 k-shot splits
 -> seed a discrete prompt (RoBERTa)
 -> report BASELINE eval accuracy (seed prompt, held-out eval set)
 -> run Algorithm 1 (MLM proposes, phi4 accuracy decides) on the feedback set
 -> report OPTIMIZED eval accuracy and the lift
 -> save the discrete prompt + full accept/reject history to JSON

Examples
--------
    # offline smoke test (no phi4 queries, deterministic stub LLM):
    FEDDTPT_MOCK=1 python run_client.py --max-iters 4 --eval-size 8 --feedback-size 6

    # real run against the local phi4 model:
    python run_client.py --shots 16 --max-iters 20 --top-k 5 --eval-size 48

Query budget <= 1 + max_iters*top_k feedback evaluations (fewer with early
convergence), each over `feedback_size` examples, plus 2*eval_size for reporting.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from feddtpt.black_box_llm import BlackBoxLLM
from feddtpt.client_optimizer import optimize
from feddtpt.data_glue import build_splits
from feddtpt.evaluator import TaskEvaluator
from feddtpt.mlm_proposer import MLMProposer
from feddtpt.tasks import TASKS


def parse_args():
    p = argparse.ArgumentParser(description="FedDTPT client discrete prompt optimizer (SST-2)")
    p.add_argument("--task", choices=sorted(TASKS), default="sst2", help="GLUE task to optimize on")
    p.add_argument("--provider", choices=["ollama", "navigator"], default="ollama",
                   help="black-box LLM backend: local Ollama, or UF NaviGator API")
    p.add_argument("--model", default=None,
                   help="model id; defaults per provider (ollama:phi4, navigator:llama-3.3-70b-instruct)")
    p.add_argument("--concurrency", type=int, default=None,
                   help="parallel inference calls (default: 4 for navigator, 1 for ollama)")
    p.add_argument("--max-tokens", type=int, default=16, help="LLM max output tokens")
    p.add_argument("--mlm-model", default="roberta-base", help="MLM proposer model")
    p.add_argument("--shots", type=int, default=16, help="k-shot train pool size")
    p.add_argument("--feedback-size", type=int, default=24, help="feedback set size (per-candidate scoring)")
    p.add_argument("--dev-size", type=int, default=0,
                   help="held-out dev set for overfitting-guard model selection (0=off)")
    p.add_argument("--eval-size", type=int, default=48, help="held-out eval set size")
    p.add_argument("--prompt-len", type=int, default=8, help="discrete prompt tokens (mlm/neutral init only)")
    p.add_argument("--top-k", type=int, default=5, help="MLM candidates per masked position")
    p.add_argument("--max-iters", type=int, default=20, help="max tuning iterations (stops early on convergence)")
    p.add_argument("--init", choices=["task", "mlm", "neutral"], default="task",
                   help="P_global seeding: task-based prompt (paper-faithful), MLM-grown, or filler")
    p.add_argument("--seed-prompt", default=None,
                   help="explicit seed prompt string (overrides --init)")
    p.add_argument("--bare", action="store_true",
                   help="no scaffolding: prompt = seed + raw input only (no instruction/answer-cue)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="client_prompt.json")
    p.add_argument("--mock", action="store_true", help="force offline stub LLM (overrides FEDDTPT_MOCK)")
    return p.parse_args()


def main():
    # Line-buffer stdout so progress streams live even when redirected to a log
    # file (block buffering would otherwise hide per-iteration output).
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except AttributeError:
        pass
    args = parse_args()
    t0 = time.time()

    task = TASKS[args.task]
    print(f"Loading {task.name.upper()} splits (verbalizer: {task.words}) ...")
    train, feedback, dev, eval_set = build_splits(
        task,
        shots=args.shots,
        feedback_size=args.feedback_size,
        dev_size=args.dev_size,
        eval_size=args.eval_size,
        seed=args.seed,
    )
    print(f"  train={len(train)}  feedback={len(feedback)}  dev={len(dev)}  eval={len(eval_set)}")

    print(f"Loading MLM proposer ({args.mlm_model}) ...")
    proposer = MLMProposer(args.mlm_model)
    if args.seed_prompt:
        init_tokens = args.seed_prompt.split()
        src = "seed-prompt"
    elif args.init == "task":
        init_tokens = task.init_prompt.split()
        src = "task"
    else:
        init_tokens = proposer.seed_prompt(args.prompt_len, strategy=args.init)
        src = args.init
    print(f"  P_global ({src}{', BARE' if args.bare else ''}): {' '.join(init_tokens)!r}  [{len(init_tokens)} tokens]")

    llm = BlackBoxLLM(model=args.model, provider=args.provider, mock=(True if args.mock else None),
                      max_tokens=args.max_tokens)
    concurrency = args.concurrency if args.concurrency else (4 if args.provider == "navigator" else 1)
    print(f"  black-box LLM: provider={args.provider} model={llm.model} concurrency={concurrency}")
    if llm.mock:
        print("  (MOCK black-box LLM -- deterministic offline stub, no live queries)")

    evaluator = TaskEvaluator(task, llm, concurrency=concurrency, bare=args.bare)
    feedback_eval_fn = evaluator.make_evaluate_fn(feedback)
    dev_eval_fn = evaluator.make_evaluate_fn(dev) if dev else None

    print("\n[A] Baseline eval accuracy (seed prompt)")
    baseline_eval = evaluator.accuracy(init_tokens, eval_set)
    print(f"    eval acc = {baseline_eval:.3f}")

    print("\n[B] Optimizing prompt (Algorithm 1: token-level + inference feedback) ...")
    result = optimize(
        evaluate_fn=feedback_eval_fn,
        proposer=proposer,
        init_tokens=init_tokens,
        top_k=args.top_k,
        max_iterations=args.max_iters,
        dev_eval_fn=dev_eval_fn,
        verbose=True,
    )

    print("\n[C] Held-out eval accuracy")
    optimized_eval = evaluator.accuracy(result.prompt, eval_set)
    print(f"    feedback-best prompt : eval acc = {optimized_eval:.3f}")
    guarded_eval = None
    if dev_eval_fn is not None:
        guarded_eval = evaluator.accuracy(result.dev_prompt, eval_set)
        print(f"    dev-selected prompt  : eval acc = {guarded_eval:.3f}  (overfitting guard)")

    print("\n" + "=" * 64)
    print(f"Feedback-best prompt : {' '.join(result.prompt)!r}")
    print(f"  feedback {result.init_acc:.3f} -> {result.best_acc:.3f}   eval {baseline_eval:.3f} -> {optimized_eval:.3f}")
    if dev_eval_fn is not None:
        print(f"Dev-selected prompt  : {' '.join(result.dev_prompt)!r}")
        print(f"  dev      {result.init_dev_acc:.3f} -> {result.dev_best_acc:.3f}   eval {baseline_eval:.3f} -> {guarded_eval:.3f}")
        # overfitting verdict
        fb_lift = optimized_eval - baseline_eval
        guard_lift = guarded_eval - baseline_eval
        print(f"Overfitting check    : feedback-best eval lift {fb_lift:+.3f} vs dev-selected {guard_lift:+.3f}")
    print(f"Loop     : {result.n_iterations} iters, converged={result.converged}")
    print(f"LLM calls: {llm.n_calls}   evaluations: {result.n_evaluations}   "
          f"time: {time.time()-t0:.0f}s")

    payload = {
        "config": vars(args),
        "seed_prompt": result.init_prompt,
        "optimized_prompt": result.prompt,
        "dev_selected_prompt": result.dev_prompt,
        "feedback_init_acc": result.init_acc,
        "feedback_best_acc": result.best_acc,
        "dev_init_acc": result.init_dev_acc,
        "dev_best_acc": result.dev_best_acc,
        "eval_baseline_acc": baseline_eval,
        "eval_optimized_acc": optimized_eval,
        "eval_guarded_acc": guarded_eval,
        "dev_trace": result.dev_trace,
        "n_iterations": result.n_iterations,
        "converged": result.converged,
        "llm_calls": llm.n_calls,
        "history": result.history,
    }
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
