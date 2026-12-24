"""The one place that talks to a language model.

Every provider here offers the same chat API, so switching is only a matter of address, key and model name.
Keys come from environment variables or the .env file. See .env.example.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass

import requests

GROQ_URL = "https://api.groq.com/openai/v1"
GROQ_MODELS = "openai/gpt-oss-120b,openai/gpt-oss-20b,qwen/qwen3.8-27b"
GOOGLE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
GOOGLE_MODELS = "gemini-3.5-flash-lite,gemini-3.8-flash,gemini-helium"
OLLAMA_URL = "http://127.0.0.1:11434"  # not "localhost", which costs 2 seconds per request on Windows
OLLAMA_PREFERRED = ("gemma4:e4b-it-qat", "gemma4:e4b")  # judged evidence best in evaluation/language_models.py

ATTEMPTS = 5
MAX_WAIT = 60  # seconds between attempts


class Unavailable(RuntimeError):
    """The model cannot be reached or refused the request, so there is no point in carrying on."""


@dataclass(frozen=True)
class Model:
    provider: str
    name: str
    url: str
    key: str = ""
    effort: str = ""  # how much a reasoning model may think before it answers
    workers: int = 2  # questions sent at the same time

    @property
    def label(self) -> str:
        return f"{self.provider}: {self.name}"


def available() -> list[Model]:
    """Models from every provider that is set up, hosted ones first."""
    env = os.environ.get
    hosted = [
        ("Company", env("RANKER_LLM_URL", ""), env("RANKER_LLM_KEY", ""), env("RANKER_LLM_MODEL", ""), "", 8),
        ("Groq", GROQ_URL, env("GROQ_API_KEY", ""), env("GROQ_MODELS") or GROQ_MODELS, "low", 2),
        ("Google AI Studio", GOOGLE_URL, env("GEMINI_API_KEY", ""), env("GEMINI_MODELS") or GOOGLE_MODELS, "low", 2),
    ]
    models = []
    for provider, url, key, names, effort, workers in hosted:
        if url and (key or provider == "Company"):
            names = [name.strip() for name in names.split(",") if name.strip()]
            models += [Model(provider, name, url.rstrip("/"), key, effort, workers) for name in names]
    return models + _ollama_models()


def _ollama_models() -> list[Model]:
    try:
        found = requests.get(f"{OLLAMA_URL}/api/tags", timeout=1.5).json().get("models", [])
    except (requests.RequestException, ValueError):
        return []
    # Smallest first: a large model can use up all the memory on an ordinary laptop.
    found.sort(key=lambda m: (m["name"] not in OLLAMA_PREFERRED, m.get("size", 0), m["name"]))
    return [Model("Ollama", m["name"], f"{OLLAMA_URL}/v1", effort="none", workers=1) for m in found]


def _post(model: Model, body: dict) -> requests.Response:
    """Sends the request, waiting and trying again when the provider is busy."""
    headers = {"Authorization": f"Bearer {model.key}"} if model.key else {}
    for attempt in range(1, ATTEMPTS + 1):
        try:
            reply = requests.post(f"{model.url}/chat/completions", json=body, headers=headers, timeout=(5, 180))
        except requests.RequestException as e:
            raise Unavailable(f"{model.provider} could not be reached ({type(e).__name__})") from None
        if reply.ok:
            return reply
        busy = reply.status_code == 429 or reply.status_code >= 500
        try:
            wait = float(reply.headers.get("retry-after", 5 * attempt))
        except ValueError:
            wait = 5 * attempt
        if not busy or attempt == ATTEMPTS or wait > MAX_WAIT:
            raise Unavailable(f"{model.provider} answered with error {reply.status_code}: {reply.text[:300]}")
        time.sleep(wait)


def chat(model: Model, system: str, user: str, schema: dict | None = None) -> str:
    """The model's reply as text, or '' if it was empty. With a schema, the reply is JSON that follows it."""
    body = {
        "model": model.name,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": 0,
        "max_completion_tokens": 2048,  # leaves room for reasoning
    }
    if model.effort:
        body["reasoning_effort"] = model.effort
    if schema:
        answer_format = {"name": "answer", "strict": True, "schema": schema}
        body["response_format"] = {"type": "json_schema", "json_schema": answer_format}
    try:
        return _post(model, body).json()["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError, ValueError):
        return ""


def ask(model: Model, system: str, user: str, schema: dict) -> dict | None:
    """The answer as a dict, or None if the model wrote something unusable."""
    try:
        answer = json.loads(chat(model, system, user, schema))
    except ValueError:
        return None
    return answer if isinstance(answer, dict) else None
