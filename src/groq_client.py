from __future__ import annotations

import os
from typing import List, Dict, Any

from groq import Groq


DEFAULT_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")


def groq_chat(system: str, user: str, context_chunks: List[str] | None = None, model: str = DEFAULT_MODEL) -> str:
    """Call Groq chat completions with optional retrieved context."""
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set. Add it to your environment variables.")
    client = Groq(api_key=api_key)

    ctx = ""
    if context_chunks:
        joined = "\n\n".join([f"[Chunk {i+1}] {c}" for i, c in enumerate(context_chunks)])
        ctx = f"\n\nRelevant transaction context:\n{joined}"

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user + ctx},
    ]

    resp = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.2,
        max_tokens=800,
    )
    return resp.choices[0].message.content
