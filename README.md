# resilient-llm-router

A single-file, dependency-light **failover router for LLM providers**. Point it at as many providers as you have keys for; it routes each call to the cheapest healthy one, fails over on errors, and *time-boxes* failures so a brief rate-limit spike doesn't permanently knock a provider out of rotation.

Built to keep long-running autonomous agent pipelines alive on free and low-cost tiers, where rate limits and quota exhaustion are the norm, not the exception.

```python
from llm_router import chat

reply = chat([{"role": "user", "content": "Summarize this in one line."}])
```

That call will try Gemini → Groq → OpenAI → … → local Ollama, in cost order, and only raise if **every** provider is exhausted.

---

## Why this exists

Most "LLM wrapper" code calls one provider and crashes when it returns a 429. In a pipeline that makes thousands of calls over hours, that's fatal. The naive fix — disable a provider on first error — is *worse*: one burst of rate-limits permanently strands you on your slowest fallback and runs never finish.

This router is the hardened version of that lesson:

- **Time-boxed disabling, not permanent.** A provider that throws repeated `429`s is benched for 10 minutes, then automatically retried. Only true billing/quota exhaustion disables it permanently for the session.
- **Consecutive-failure escalation.** A provider is benched only after *N* consecutive 429s (default 8); any success resets the counter. One-off blips don't matter.
- **Cost-aware ordering.** Providers are tried cheapest-first (free tiers and local models before paid APIs), so you only pay when you have to.
- **Per-provider pacing.** Configurable minimum gap between calls per provider, to stay under RPM limits instead of tripping them.
- **Deterministic response caching.** Identical low-temperature calls are served from a local SQLite cache — free, and reproducible.
- **Output normalization.** Some models emit non-breaking/narrow Unicode spaces inside numbers (`"12 h"`, `"3.5 weeks"`) that silently break downstream regex. The router normalizes these at the source.

## Supported providers

Gemini (billing + free tier), Groq, OpenAI, Anthropic, Cerebras, OpenRouter, Mistral, and local **Ollama** as the always-available last resort. Add or remove providers by editing one ordered list.

## Design at a glance

```
chat(messages)
   │
   ├─ cache hit?  ──────────────► return cached
   │
   ├─ for provider in PRIORITY (cheapest first):
   │      ├─ disabled & not expired?  → skip
   │      ├─ wait for per-provider min gap
   │      ├─ call provider
   │      │     ├─ success         → reset failures, cache, return
   │      │     ├─ 429 / rate-limit → bump counter; bench 10 min if ≥ threshold
   │      │     └─ quota/billing    → bench permanently (this session)
   │      └─ next provider
   │
   └─ all exhausted → raise RouterExhausted
```

The disable table is `{provider: (reason, expiry_ts)}`. `expiry_ts=None` means permanent; any timestamp auto-re-enables the provider once the clock passes it. That one data-structure change is the difference between a pipeline that recovers and one that quietly degrades to its slowest model and never finishes.

## Configuration

Everything is environment-driven; no keys are hard-coded.

```bash
GEMINI_API_KEY=...
GROQ_API_KEY=...
OPENAI_API_KEY=...
OLLAMA_URL=http://localhost:11434
GEMINI_MIN_CALL_GAP=3      # per-provider pacing (seconds)
GROQ_MIN_CALL_GAP=3
LLM_CACHE_ENABLED=true
```

Only the providers whose keys are present are added to the rotation.

## Run it

```bash
pip install -r requirements.txt
cp .env.example .env        # add whatever keys you have
python example.py
```

## License

MIT — see [LICENSE](LICENSE).

---

*Extracted and generalized from the LLM infrastructure layer of a production autonomous pipeline. The application-specific logic (scraping, scoring, document generation) is not included — this repo is just the routing/resilience core.*
