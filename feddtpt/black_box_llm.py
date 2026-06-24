"""
Black-box LLM wrapper (the paper's inference API `f`).

The optimizer only ever sees PREDICTION ACCURACY from this object -- never logits
or gradients -- which is exactly the black-box setting FedDTPT targets. Here the
black box is a local Ollama model (defaults to `phi4`), but anything with a
text-in/label-out interface works.

The prompt fed to the model is:

    <discrete prompt tokens>
    Review: <sentence>
    Sentiment (positive or negative):

where the discrete prompt tokens are what the optimizer searches over. The fixed
template + verbalizer ({0: negative, 1: positive}) mirrors the k-shot GLUE/SST-2
setup used in the paper.

Set the env var FEDDTPT_MOCK=1 to use a deterministic offline stub instead of
calling Ollama (handy for smoke-testing the pipeline without spending queries).
"""

from __future__ import annotations

import os
from typing import Iterable, Sequence

LABELS = {0: "negative", 1: "positive"}
LABEL_WORDS = ("positive", "negative")

# UF NaviGator Toolkit API (OpenAI-compatible). Free GatorLink credits.
DEFAULT_NAVIGATOR_BASE_URL = "https://api.ai.it.ufl.edu/v1"
DEFAULT_NAVIGATOR_MODEL = "llama-3.3-70b-instruct"


def resolve_api_key(explicit: str | None = None,
                    env_var: str = "NAVIGATOR_API_KEY",
                    files=("~/.navigator_key",)) -> str | None:
    """Find the API key from (in order): explicit arg, env var, or a local file.

    The key is never hardcoded. Preferred: write it to ~/.navigator_key (chmod 600)
    or `export NAVIGATOR_API_KEY=...`.
    """
    if explicit:
        return explicit.strip()
    env = os.environ.get(env_var)
    if env:
        return env.strip()
    for path in files:
        p = os.path.expanduser(path)
        if os.path.exists(p):
            with open(p) as f:
                key = f.read().strip()
            if key:
                return key
    return None


def join_prompt_tokens(prompt_tokens: Sequence[str]) -> str:
    """Render the discrete prompt token list as a single prefix string."""
    return " ".join(t for t in prompt_tokens if t)


def build_prompt(prompt_tokens: Sequence[str], sentence: str) -> str:
    prefix = join_prompt_tokens(prompt_tokens)
    return (
        f"{prefix}\n"
        f"Review: {sentence}\n"
        f"Sentiment (positive or negative):"
    )


def extract_label(response: str) -> str:
    """Parse the model's free-text answer into 'positive'/'negative'/'unknown'."""
    text = response.lower()
    for line in reversed(text.splitlines()):
        # 'positive'/'negative' both contain no overlap, check both per line
        has_pos = "positive" in line
        has_neg = "negative" in line
        if has_pos and not has_neg:
            return "positive"
        if has_neg and not has_pos:
            return "negative"
        if has_pos and has_neg:
            # ambiguous line: take whichever appears last
            return "positive" if line.rfind("positive") > line.rfind("negative") else "negative"
    return "unknown"


class BlackBoxLLM:
    """Query-only interface to the downstream classifier model."""

    def __init__(
        self,
        model: str | None = None,
        provider: str = "ollama",
        temperature: float = 0.0,
        mock: bool | None = None,
        base_url: str = DEFAULT_NAVIGATOR_BASE_URL,
        api_key: str | None = None,
        max_tokens: int = 16,
        timeout: int = 60,
        max_retries: int = 6,
        max_backoff: float = 30.0,
    ):
        self.provider = provider
        self.temperature = temperature
        self.mock = (os.environ.get("FEDDTPT_MOCK") == "1") if mock is None else mock
        self.base_url = base_url.rstrip("/")
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_retries = max_retries
        self.max_backoff = max_backoff
        self.n_calls = 0  # query-budget counter

        if provider == "ollama":
            self.model = model or "phi4"
            self.api_key = None
        elif provider in ("navigator", "openai"):
            self.model = model or DEFAULT_NAVIGATOR_MODEL
            self.api_key = None if self.mock else resolve_api_key(api_key)
            if not self.mock and not self.api_key:
                raise RuntimeError(
                    "No NaviGator API key found. Write it to ~/.navigator_key "
                    "(chmod 600) or `export NAVIGATOR_API_KEY=...`."
                )
        else:
            raise ValueError(f"unknown provider: {provider!r}")

    # -- generic transport (task-agnostic) ------------------------------------
    def complete(self, prompt: str) -> str:
        """Send a fully-built prompt to the backend, return the raw answer text."""
        self.n_calls += 1
        if self.mock:
            return self._mock_complete(prompt)
        return self._ollama_chat(prompt) if self.provider == "ollama" else self._openai_chat(prompt)

    def _mock_complete(self, prompt: str) -> str:
        # Deterministic stub containing a word for both yes/no and pos/neg tasks,
        # so any GlueTask.parse finds something. Not meaningful accuracy.
        return "yes positive" if (hash(prompt) & 1) else "no negative"

    # -- single prediction (SST-2 convenience; used by check_navigator) -------
    def predict(self, prompt_tokens: Sequence[str], sentence: str) -> str:
        return extract_label(self.complete(build_prompt(prompt_tokens, sentence)))

    def _ollama_chat(self, prompt: str) -> str:
        from ollama import chat  # lazy import so dataset/mock paths need no Ollama

        resp = chat(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": self.temperature},
        )
        return resp.message.content.strip()

    def _openai_chat(self, prompt: str) -> str:
        """OpenAI-compatible chat completion (UF NaviGator API), with backoff.

        Retries on 429 (rate limit) and 5xx, honoring a Retry-After header when
        present, with exponential backoff + jitter. A single transient error no
        longer aborts a multi-thousand-call run.
        """
        import random
        import sys
        import time

        import requests

        url = f"{self.base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }

        # Transient at the LiteLLM proxy: 429 rate-limit, 5xx, and 400 auth/throttle
        # hiccups under concurrency (ProxyException) all recover on retry. Hard auth
        # failures (401/403) are fatal -- fail fast with a clear message.
        RETRYABLE = {400, 408, 409, 429, 500, 502, 503, 504}
        FATAL_AUTH = {401, 403}

        last_detail = None
        for attempt in range(self.max_retries):
            try:
                resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
                if resp.status_code in FATAL_AUTH:
                    raise RuntimeError(
                        f"NaviGator auth failed ({resp.status_code}). Check the key in "
                        f"~/.navigator_key. Response: {resp.text[:200]}")
                if resp.status_code in RETRYABLE:
                    retry_after = resp.headers.get("Retry-After")
                    wait = (float(retry_after) if retry_after
                            else min(2.0 ** attempt + random.random(), self.max_backoff))
                    last_detail = f"HTTP {resp.status_code}: {resp.text[:160]}"
                    if attempt == 0 or attempt == self.max_retries - 1:
                        print(f"  [api] {resp.status_code} from proxy, retrying "
                              f"(attempt {attempt+1}/{self.max_retries})", file=sys.stderr, flush=True)
                    time.sleep(wait)
                    continue
                resp.raise_for_status()
                return resp.json()["choices"][0]["message"]["content"].strip()
            except requests.exceptions.RequestException as e:
                last_detail = str(e)
                time.sleep(min(2.0 ** attempt + random.random(), self.max_backoff))
        raise RuntimeError(f"NaviGator request failed after {self.max_retries} retries: {last_detail}")

    # Note: batched, task-aware accuracy now lives in feddtpt.evaluator.TaskEvaluator,
    # which supports any GlueTask and concurrent inference.
