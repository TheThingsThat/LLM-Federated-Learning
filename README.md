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
  --feedback-pool 160 --dg-size 16 --eval-size 200

pytest -q                         # unit tests (no network/model needed for the core)
```

## Findings (GLUE SST-2, Llama-3.1-8B, held-out eval)

- Optimizing a **strong, well-scaffolded** prompt saturates / overfits (no held-out gain).
  Removing scaffolding and starting from a plainer seed restores headroom.
- **Single client (bare):** baseline ≈ 0.87 → optimized ≈ 0.89 (**+1.5–2.0**), with a
  coherent, interpretable edit.
- **10-client federated**, faithful Algorithm-2 DBSCAN aggregation, round 1:
  0.905 → **0.935 (+3.0)** — aggregation across non-iid clients beats the single client.
- Matches the paper's *mechanism*: with a strong model + good prompt, discrete
  optimization alone overfits, and the reported gains depend on the feedback loop
  **plus** federated aggregation. Absolute lifts are smaller here (single machine,
  k-shot scale, 8B vs. the paper's full setup).

See module docstrings for the per-equation mapping to the paper.

## Status / caveats

- Server-side aggregation is implemented and validated; the federated loop runs but a
  full multi-round 10-client run is query-heavy (~75 min on the API). Results above are
  held-out but single-seed — directional, not yet statistically tightened.
- DBSCAN aggregation can grow/degrade the prompt across many rounds (token-cluster
  growth under client disagreement); round 1 is typically the cleanest.
