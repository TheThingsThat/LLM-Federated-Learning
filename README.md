# FedDTPT (single-machine reimplementation)

A faithful, runnable reimplementation of **FedDTPT — Federated Discrete and
Transferable Prompt Tuning for Black-Box LLMs** ([arXiv:2411.00985](https://arxiv.org/abs/2411.00985)),
built to study the method on a single machine.

The prompt is a sequence of **discrete vocabulary tokens** optimized in a strictly
**black-box** setting: the optimizer only ever sees the downstream LLM's prediction
*accuracy* — never gradients or logits. A masked language model (RoBERTa) proposes
candidate tokens; the black-box LLM's accuracy decides which to keep.

## What's implemented

| Component | Paper | File |
|---|---|---|
| Client token-level optimization w/ inference feedback | Algorithm 1 | [`feddtpt/client_optimizer.py`](feddtpt/client_optimizer.py) |
| Server semantic aggregation (attention + elbow + DBSCAN) | Algorithm 2 | [`feddtpt/server_aggregation.py`](feddtpt/server_aggregation.py) |
| Federated round loop + non-iid (Dirichlet) partitioning | Fig. 1 | [`feddtpt/federated.py`](feddtpt/federated.py) |
| MLM proposer (RoBERTa fill-mask + token embeddings) | — | [`feddtpt/mlm_proposer.py`](feddtpt/mlm_proposer.py) |
| Black-box LLM backend (Ollama **or** UF NaviGator API) | — | [`feddtpt/black_box_llm.py`](feddtpt/black_box_llm.py) |
| GLUE tasks, verbalizers, k-shot loader | — | [`feddtpt/tasks.py`](feddtpt/tasks.py), [`feddtpt/data_glue.py`](feddtpt/data_glue.py) |

Backends: a local **Ollama** model (e.g. `phi4`) or the OpenAI-compatible **UF
NaviGator** API (`llama-3.1-8b-instruct`, etc.). The API key is read from
`~/.navigator_key` or `NAVIGATOR_API_KEY` — never hard-coded.

## Setup

```bash
pip install -r requirements.txt
# For the NaviGator backend:
printf '%s' 'sk-YOUR_KEY' > ~/.navigator_key && chmod 600 ~/.navigator_key
python check_navigator.py        # verify connectivity
```

## Usage

```bash
# Single client, GLUE SST-2 via the NaviGator API (bare prompt, no scaffolding):
python -u run_client.py --task sst2 --provider navigator \
  --model llama-3.1-8b-instruct --mlm-model roberta-large --bare \
  --seed-prompt "determine whether the tone of the following text is positive and negative" \
  --feedback-size 64 --eval-size 200 --top-k 5 --max-iters 12

# Federated: N clients, Dirichlet non-iid, faithful DBSCAN (Algorithm 2) aggregation:
python -u run_federated.py --task sst2 --provider navigator \
  --model llama-3.1-8b-instruct --mlm-model roberta-large --bare \
  --clients 10 --alpha 0.5 --rounds 3 --aggregator dbscan \
  --feedback-pool 160 --dg-size 16 --eval-size 200 --out fed.json

# Each round is checkpointed atomically to --out. If a long run is interrupted,
# relaunch the SAME command with --resume to continue from the last finished round
# (matching flags required; --rounds may be increased to add more rounds):
python -u run_federated.py ... --rounds 3 --out fed.json --resume

pytest -q                         # unit tests (no network/model needed for the core)
```

## Findings (GLUE SST-2, Llama-3.1-8B-Instruct, bare prompt)

We investigated *why* this faithful single-machine reimplementation underperforms the
paper's reported **0.956** on Llama-3.1-8B SST-2, and systematically ruled out three
hypotheses. Headline numbers are on the **full SST-2 validation set (n=872)**:

| Prompt | full-val acc |
|---|---|
| 12-token seed (our baseline) | 0.889 |
| *paper Manual baseline* | *0.874* |
| 12-token, 10-client federated (round 1) | 0.924 |
| 50-token hand-written seed | 0.924 |
| 50-token optimized (best) | **0.936** |
| *paper FedDTPT* | *0.956* |

- **Our baseline reproduces the paper's.** The plain 12-token seed (0.889) ≈ the paper's
  Manual prompt (0.874); our best optimized prompt (0.936) lands ~2pp short of FedDTPT.
- **Federated aggregation is the only real lift.** 10-client, faithful Algorithm-2 DBSCAN:
  round 1 lifts 0.905 → 0.935 (**+3.0**) on a 200-sample held-out set. But rounds 2–3
  *plateau* while clients race to local 1.000 and the global prompt degrades into
  word-salad — the multi-round loop overfits past round 1.
- **Prompt length does not help (ruled out).** A 50-token prompt overfits *harder*:
  single-client discrete optimization drives the feedback set to 1.000 with **+0.000**
  held-out gain. The lift came from the richer hand-written seed, not the search.
- **Data scale does not close the gap (ruled out).** Quadrupling the feedback set
  (64 → 256) defeats memorization (in-sample 1.000 → 0.957) but held-out stays pinned
  at 0.925 (**+0.000**).
- **Eval sampling is not the cause (ruled out).** Full validation (872) tracks the
  200-sample within ±1.6pp, so the 200-sample was representative.

**Conclusion.** Length, data scale, and eval sampling are all ruled out. The residual ~2pp
is attributable to the paper's heavier optimization budget (≈150-token prompts, large query
budget) and its under-specified MLM-feedback realization — the regime this project
deliberately did not chase. The core *mechanism* reproduces (discrete optimization overfits
at k-shot scale; the only robust held-out gain comes from federated aggregation), but the
absolute lift from the discrete search alone is ~0–1pp (within noise) in our realization.

See module docstrings for the per-equation mapping to the paper.

## Status / caveats

- Server-side aggregation is implemented and validated; the federated loop runs but a
  full multi-round 10-client run is query-heavy (~75 min on the API). Per-round atomic
  checkpointing + `--resume` let such a run survive interruption and continue in chunks.
  Results above are held-out but single-seed — directional, not yet statistically tightened.
- DBSCAN aggregation can grow/degrade the prompt across many rounds (token-cluster
  growth under client disagreement); round 1 is typically the cleanest.
- NaviGator API throughput is the run bottleneck, not local compute. The proxy sustains
  ~5,000 tokens/s (onset of 429s around concurrency 16 / ~45 req/s on a ~114-tok request),
  but its headroom varies hour-to-hour on the shared endpoint. `--concurrency 8` is the
  robust setting (clean under sustained load); 12 is faster but rides the rate-limit edge.
  Measure with the raw-request sweep before sizing a long run.
