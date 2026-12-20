"""Thin wrapper around NVIDIA NIM.

NIM exposes an OpenAI-compatible API, so the standard `openai` SDK works:
we only point `base_url` at NIM. Keeping all model calls in this one class
means tests can swap in a fake without touching the network.
"""
from openai import OpenAI

from .config import Settings


class NimClient:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._client = OpenAI(base_url=settings.nim_base_url, api_key=settings.nim_api_key)
        self._embed_client = OpenAI(base_url=settings.nim_embed_base_url, api_key=settings.nim_api_key)

    def chat(self, messages: list[dict], tools: list[dict] | None = None):
        """Return the assistant message (may contain tool calls)."""
        response = self._client.chat.completions.create(
            model=self.settings.chat_model,
            messages=messages,
            tools=tools or None,
            temperature=0.2,
            max_tokens=512,
        )
        return response.choices[0].message

    def embed(self, texts: list[str], input_type: str) -> list[list[float]]:
        """Embed texts. NVIDIA retrieval embedders need `input_type`:
        "passage" for documents being indexed, "query" for user questions."""
        response = self._embed_client.embeddings.create(
            model=self.settings.embed_model,
            input=texts,
            encoding_format="float",
            extra_body={"input_type": input_type, "truncate": "END"},
        )
        return [item.embedding for item in response.data]
