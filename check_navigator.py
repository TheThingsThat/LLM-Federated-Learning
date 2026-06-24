"""
Connectivity check for the UF NaviGator API.

Run AFTER you've placed your key (see below). It:
  1. confirms a key is found,
  2. lists the models your key can access (GET /v1/models),
  3. does one tiny classification call with llama-3.3-70b-instruct.

Key location (either works):
  - file:   printf '%s' 'YOUR_KEY' > ~/.navigator_key && chmod 600 ~/.navigator_key
  - env:    export NAVIGATOR_API_KEY='YOUR_KEY'

Usage:
  python check_navigator.py
"""

import sys

import requests

from feddtpt.black_box_llm import (
    DEFAULT_NAVIGATOR_BASE_URL,
    DEFAULT_NAVIGATOR_MODEL,
    BlackBoxLLM,
    resolve_api_key,
)

key = resolve_api_key()
if not key:
    print("No key found. Put it in ~/.navigator_key (chmod 600) or "
          "`export NAVIGATOR_API_KEY=...`, then re-run.")
    sys.exit(1)
print(f"[ok] key found (ends in ...{key[-4:]})")

headers = {"Authorization": f"Bearer {key}"}

# 1) list models
try:
    r = requests.get(f"{DEFAULT_NAVIGATOR_BASE_URL}/models", headers=headers, timeout=30)
    print(f"[ok] GET /models -> {r.status_code}")
    if r.ok:
        ids = sorted(m.get("id", "?") for m in r.json().get("data", []))
        print("     available models:")
        for m in ids:
            print(f"       - {m}")
except Exception as e:
    print(f"[warn] /models failed: {e}")

# 2) one classification call through the actual BlackBoxLLM path
print(f"\n[..] test classification via {DEFAULT_NAVIGATOR_MODEL} ...")
llm = BlackBoxLLM(provider="navigator")
pred = llm.predict(["classify", "the", "sentiment"], "a wonderful, deeply moving film")
print(f"[ok] prediction = {pred!r}  (expected: positive)")
print("\nNaviGator backend is working. Run, e.g.:")
print("  python -u run_client.py --provider navigator --init task "
      "--shots 16 --feedback-size 20 --top-k 3 --max-iters 12 --eval-size 24")
