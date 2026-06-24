"""Minimal usage example for resilient-llm-router."""
import logging
from llm_router import chat, RouterExhausted

logging.basicConfig(level=logging.INFO)

messages = [
    {"role": "system", "content": "You are concise."},
    {"role": "user", "content": "Name three benefits of provider failover, one line each."},
]

try:
    print(chat(messages, temperature=0.2, max_tokens=200))
except RouterExhausted as e:
    print(f"Every provider failed: {e}")
