"""Checkpoint/resume I/O layer of the run_federated.py *script* (not the library).

Exercises the disk-facing helpers -- _atomic_write_json and _load_resume -- with no
model or network. Covers crash-safe temp cleanup, config-mismatch aborts, backward
compatibility with pre-`--resume` checkpoints, and malformed/gappy rejection.

Run via `python -m pytest` (repo root on sys.path); a defensive sys.path insert below
also makes `import run_federated` work under other invocations.
"""

import argparse
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import run_federated as rf


def _cfg(**over):
    """A full argparse-style config dict (every key main() would set)."""
    base = dict(
        task="sst2", provider="navigator", model=None, mlm_model="roberta-large",
        max_tokens=16, clients=2, alpha=0.3, rounds=3, aggregator="dbscan",
        min_samples=2, shots=16, feedback_pool=80, dg_size=24, eval_size=200,
        top_k=5, max_iters=12, concurrency=None, init="task",
        seed_prompt="determine whether good", bare=True, prompt_len=8, seed=42,
        out="x.json", resume=True, mock=False,
    )
    base.update(over)
    return base


def _write_ckpt(path, rounds=2, cfg=None):
    cfg = dict(cfg or _cfg())
    cfg["out"] = str(path)
    obj = {
        "config": cfg,
        "init_prompt": ["determine", "whether", "good"],
        "final_global_prompt": ["determine", "whether", "great"],
        "init_eval": 0.8,
        "final_eval": 0.9,
        "rounds": [{"round": i + 1, "global_prompt": "p", "global_eval_acc": 0.9,
                    "clients": []} for i in range(rounds)],
        "client_sizes": [40, 40],
        "llm_calls": 1234,
    }
    with open(path, "w") as f:
        json.dump(obj, f)
    return cfg


# -- _atomic_write_json -------------------------------------------------------
def test_atomic_write_roundtrip(tmp_path):
    p = tmp_path / "out.json"
    rf._atomic_write_json(str(p), {"a": 1, "b": [2, 3]})
    assert json.load(open(p)) == {"a": 1, "b": [2, 3]}
    assert not list(tmp_path.glob("*.tmp"))


def test_atomic_write_cleans_temp_and_keeps_original_on_failure(tmp_path):
    p = tmp_path / "out.json"
    p.write_text('{"keep": true}')                         # pre-existing good checkpoint
    with pytest.raises(TypeError):
        rf._atomic_write_json(str(p), {"bad": {1, 2, 3}})  # a set is not JSON-serializable
    assert not list(tmp_path.glob("*.tmp"))                # partial temp removed
    assert json.load(open(p)) == {"keep": True}            # original untouched (no os.replace)


# -- _load_resume -------------------------------------------------------------
def test_load_resume_ok(tmp_path):
    p = tmp_path / "ckpt.json"
    cfg = _write_ckpt(p, rounds=2)
    state, calls, completed = rf._load_resume(argparse.Namespace(**cfg))
    assert (completed, calls) == (2, 1234)
    assert state["global_prompt"] == ["determine", "whether", "great"]


def test_load_resume_aborts_on_changed_seed(tmp_path):
    p = tmp_path / "ckpt.json"
    cfg = _write_ckpt(p)
    with pytest.raises(SystemExit, match="config mismatch"):
        rf._load_resume(argparse.Namespace(**{**cfg, "seed": 999}))


def test_load_resume_allows_changed_rounds_and_concurrency(tmp_path):
    p = tmp_path / "ckpt.json"
    cfg = _write_ckpt(p, rounds=2)
    # rounds + concurrency are result-irrelevant -> resuming with new values must NOT abort
    state, _, completed = rf._load_resume(argparse.Namespace(**{**cfg, "rounds": 5, "concurrency": 8}))
    assert completed == 2


def test_load_resume_backward_compat_missing_new_keys(tmp_path):
    # F8: a checkpoint written before --aggregator/--min-samples existed must still resume.
    p = tmp_path / "old.json"
    old = _cfg()
    del old["aggregator"], old["min_samples"]
    _write_ckpt(p, rounds=1, cfg=old)
    cur = _cfg(out=str(p), rounds=3)                       # current args DO have those keys
    state, _, completed = rf._load_resume(argparse.Namespace(**cur))
    assert completed == 1                                  # tolerated, not a false-positive abort


def test_load_resume_aborts_on_malformed_json(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text("{ not valid json")
    with pytest.raises(SystemExit, match="cannot read checkpoint"):
        rf._load_resume(argparse.Namespace(**_cfg(out=str(p))))


def test_load_resume_aborts_on_missing_required_key(tmp_path):
    p = tmp_path / "partial.json"
    with open(p, "w") as f:                                # valid JSON but no init_prompt etc.
        json.dump({"config": _cfg(out=str(p)), "rounds": []}, f)
    with pytest.raises(SystemExit, match="cannot read checkpoint"):
        rf._load_resume(argparse.Namespace(**_cfg(out=str(p))))


def test_load_resume_aborts_on_noncontiguous_rounds(tmp_path):
    p = tmp_path / "gappy.json"
    cfg = _cfg(out=str(p))
    obj = {"config": cfg, "init_prompt": ["a"], "init_eval": 0.5,
           "final_global_prompt": ["a"], "final_eval": 0.5,
           "rounds": [{"round": 1}, {"round": 3}], "llm_calls": 0}   # gap 1 -> 3
    with open(p, "w") as f:
        json.dump(obj, f)
    with pytest.raises(SystemExit, match="non-contiguous"):
        rf._load_resume(argparse.Namespace(**cfg))
