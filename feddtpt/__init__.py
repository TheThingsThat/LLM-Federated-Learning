"""
FedDTPT -- a faithful, runnable implementation of the prompt-optimization method
from "FedDTPT: Federated Discrete and Transferable Prompt Tuning for Black-Box
Large Language Models" (arXiv 2411.00985).

This milestone implements the CLIENT side (paper's Algorithm 1): a gradient-free,
token-level discrete prompt search where a masked language model (RoBERTa)
proposes candidate tokens and the black-box LLM's prediction *accuracy* decides
which candidate to keep.

Submodules are imported lazily by callers so that the pure-Python optimizer
(`client_optimizer`) can be unit-tested without torch/transformers installed.
"""

__all__ = [
    "black_box_llm",
    "mlm_proposer",
    "data_sst2",
    "client_optimizer",
    "server_aggregation",
]
