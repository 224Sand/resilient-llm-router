"""
resilient-llm-router
=====================
A failover router across multiple LLM providers with time-boxed disabling,
cost-aware ordering, per-provider pacing, and deterministic caching.

Single file, standard-library + `requests`. No keys hard-coded — providers are
activated only when their API key is present in the environment.

    from llm_router import chat
    print(chat([{"role": "user", "content": "hello"}]))
"""
import os
import re
import json
import time
import sqlite3
import hashlib
import logging
from pathlib import Path

import requests

log = logging.getLogger("llm_router")

# ──────────────────────────────────────────────────────────────────────────
# Resilience state
#   _DISABLED: {provider: (reason, expiry_ts)}.  expiry_ts=None => permanent
#   (this session); a timestamp => auto-re-enable once time passes it.
# ──────────────────────────────────────────────────────────────────────────
_DISABLED = {}
_CONSEC_429 = {}                 # provider -> consecutive 429 count
_PROVIDER_LAST_CALL = {}         # provider -> last call wall-clock

_MAX_CONSEC_429 = int(os.getenv("MAX_CONSEC_429", "8"))
_DISABLE_ON_429_TTL = int(os.getenv("DISABLE_ON_429_TTL", "600"))   # 10 min
_MIN_CALL_GAP = float(os.getenv("MIN_CALL_GAP", "2.0"))
_OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
_OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3")
_OLLAMA_TIMEOUT = int(os.getenv("OLLAMA_TIMEOUT", "45"))

# Cheapest-first. Free tiers and local models before paid APIs.
PRIORITY = ["gemini_free", "groq", "gemini", "openai", "ollama"]


class RouterExhausted(RuntimeError):
    """Raised when every eligible provider failed for a single call."""


# ── disable bookkeeping ───────────────────────────────────────────────────
def _is_disabled(provider):
    entry = _DISABLED.get(provider)
    if not entry:
        return False
    _reason, expiry = entry
    if expiry is None:
        return True                       # permanent (billing/quota)
    if time.time() >= expiry:             # time-box elapsed → re-enable
        _DISABLED.pop(provider, None)
        _CONSEC_429.pop(provider, None)
        log.info("re-enabling %s (cooldown elapsed)", provider)
        return False
    return True


def _disable(provider, reason, ttl=None):
    expiry = None if ttl is None else time.time() + ttl
    _DISABLED[provider] = (reason, expiry)
    log.warning("disabling %s: %s (ttl=%s)", provider, reason, ttl)


def _note_failure(provider, err):
    text = str(err).lower()
    if any(s in text for s in ("quota", "billing", "exceeded your current",
                               "insufficient_quota", "payment")):
        _disable(provider, "quota/billing exhausted", ttl=None)
        return
    if "429" in text or "rate" in text or "resource_exhausted" in text:
        _CONSEC_429[provider] = _CONSEC_429.get(provider, 0) + 1
        if _CONSEC_429[provider] >= _MAX_CONSEC_429:
            _disable(provider, f"{_MAX_CONSEC_429} consecutive 429s",
                     ttl=_DISABLE_ON_429_TTL)


def _note_success(provider):
    _CONSEC_429.pop(provider, None)


def _pace(provider):
    gap_env = os.getenv(f"{provider.upper()}_MIN_CALL_GAP")
    gap = float(gap_env) if gap_env else _MIN_CALL_GAP
    wait = gap - (time.time() - _PROVIDER_LAST_CALL.get(provider, 0.0))
    if wait > 0:
        time.sleep(wait)
    _PROVIDER_LAST_CALL[provider] = time.time()


def _normalize_whitespace(text):
    """Some models emit narrow/non-breaking spaces inside numbers ('12 h')
    that break downstream regex. Normalize to ASCII space at the source."""
    if not text:
        return text
    return text.replace(" ", " ").replace("\xa0", " ").replace(" ", " ")


# ── tiny deterministic cache ──────────────────────────────────────────────
def _cache_enabled(temperature):
    if os.getenv("LLM_CACHE_ENABLED", "true").lower() not in ("1", "true", "yes", "on"):
        return False
    return float(temperature or 0.0) <= float(os.getenv("LLM_CACHE_MAX_TEMPERATURE", "0.2"))


def _cache_conn():
    path = Path(os.getenv("LLM_CACHE_PATH", ".llm_cache.db"))
    conn = sqlite3.connect(str(path))
    conn.execute("CREATE TABLE IF NOT EXISTS llm_cache "
                 "(k TEXT PRIMARY KEY, v TEXT NOT NULL, created_at REAL NOT NULL)")
    return conn


def _cache_key(messages, temperature, max_tokens):
    raw = json.dumps({"m": messages, "t": temperature, "x": max_tokens},
                     sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def _cache_get(key):
    try:
        with _cache_conn() as c:
            row = c.execute("SELECT v FROM llm_cache WHERE k=?", (key,)).fetchone()
            return _normalize_whitespace(row[0]) if row else None
    except sqlite3.Error:
        return None


def _cache_put(key, value):
    try:
        with _cache_conn() as c:
            c.execute("INSERT OR REPLACE INTO llm_cache VALUES (?,?,?)",
                      (key, value, time.time()))
    except sqlite3.Error:
        pass


# ── provider adapters (only the ones with keys get used) ──────────────────
def _call_groq(messages, temperature, max_tokens):
    from groq import Groq
    client = Groq(api_key=os.getenv("GROQ_API_KEY"), max_retries=0)
    model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    r = client.chat.completions.create(model=model, messages=messages,
                                       temperature=temperature, max_tokens=max_tokens)
    return r.choices[0].message.content.strip()


def _call_openai(messages, temperature, max_tokens):
    from openai import OpenAI
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"), max_retries=0)
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    r = client.chat.completions.create(model=model, messages=messages,
                                       temperature=temperature, max_tokens=max_tokens)
    return r.choices[0].message.content.strip()


def _call_gemini(messages, temperature, max_tokens, key_env="GEMINI_API_KEY"):
    key = os.getenv(key_env)
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    url = (f"https://generativelanguage.googleapis.com/v1beta/models/"
           f"{model}:generateContent?key={key}")
    system, contents = None, []
    for m in messages:
        if m["role"] == "system":
            system = {"role": "system", "parts": [{"text": m["content"]}]}
        else:
            role = "model" if m["role"] == "assistant" else "user"
            contents.append({"role": role, "parts": [{"text": m["content"]}]})
    payload = {"contents": contents,
               "generationConfig": {"temperature": temperature,
                                    "maxOutputTokens": max_tokens}}
    if system:
        payload["systemInstruction"] = system
    r = requests.post(url, json=payload, timeout=90)
    if r.status_code != 200:
        raise RuntimeError(f"Gemini {r.status_code}: {r.text[:300]}")
    return r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()


def _call_gemini_free(messages, temperature, max_tokens):
    return _call_gemini(messages, temperature, max_tokens, key_env="GEMINI_FREE_API_KEY")


def _call_ollama(messages, temperature, max_tokens):
    r = requests.post(f"{_OLLAMA_URL}/api/chat",
                      json={"model": _OLLAMA_MODEL, "messages": messages,
                            "stream": False,
                            "options": {"temperature": temperature,
                                        "num_predict": max_tokens}},
                      timeout=_OLLAMA_TIMEOUT)
    if r.status_code != 200:
        raise RuntimeError(f"Ollama {r.status_code}: {r.text[:200]}")
    return r.json().get("message", {}).get("content", "").strip()


_ADAPTERS = {
    "groq": (_call_groq, "GROQ_API_KEY"),
    "openai": (_call_openai, "OPENAI_API_KEY"),
    "gemini": (_call_gemini, "GEMINI_API_KEY"),
    "gemini_free": (_call_gemini_free, "GEMINI_FREE_API_KEY"),
    "ollama": (_call_ollama, None),                 # local: always eligible
}


def _eligible(provider):
    if provider not in _ADAPTERS:
        return False
    _fn, key_env = _ADAPTERS[provider]
    if key_env and not os.getenv(key_env):
        return False
    return not _is_disabled(provider)


# ── public entry point ────────────────────────────────────────────────────
def chat(messages, temperature=0.2, max_tokens=1024):
    """Route one chat call across providers (cheapest-first) with failover."""
    if _cache_enabled(temperature):
        key = _cache_key(messages, temperature, max_tokens)
        hit = _cache_get(key)
        if hit is not None:
            return hit

    last_err = None
    for provider in PRIORITY:
        if not _eligible(provider):
            continue
        fn = _ADAPTERS[provider][0]
        try:
            _pace(provider)
            out = _normalize_whitespace(fn(messages, temperature, max_tokens))
            if not out:
                raise RuntimeError("empty response")
            _note_success(provider)
            if _cache_enabled(temperature):
                _cache_put(_cache_key(messages, temperature, max_tokens), out)
            return out
        except Exception as e:                       # noqa: BLE001 — bench & failover
            last_err = e
            log.warning("provider %s failed: %s", provider, str(e)[:160])
            _note_failure(provider, e)

    raise RouterExhausted(f"all providers exhausted; last error: {last_err}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print(chat([{"role": "user", "content": "Say hi in five words."}]))
