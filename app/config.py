"""Settings, read from environment variables.

The same code runs against NVIDIA's hosted API catalogue (build.nvidia.com)
or a self-hosted NIM container inside your own network: only NIM_BASE_URL
changes. That switch is the heart of the "sovereign AI" story in the README.
"""
import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    nim_base_url: str
    nim_embed_base_url: str
    nim_api_key: str
    chat_model: str
    embed_model: str
    top_k: int
    max_agent_steps: int


def load_settings() -> Settings:
    return Settings(
        nim_base_url=os.getenv("NIM_BASE_URL", "https://integrate.api.nvidia.com/v1"),
        # Self-hosted NIM runs chat and embedding models as separate containers,
        # so the embedder can have its own URL. Defaults to the chat URL.
        nim_embed_base_url=os.getenv("NIM_EMBED_BASE_URL") or os.getenv("NIM_BASE_URL", "https://integrate.api.nvidia.com/v1"),
        # A self-hosted NIM usually needs no key; any non-empty string works there.
        nim_api_key=os.getenv("NVIDIA_API_KEY", "not-needed-for-self-hosted"),
        chat_model=os.getenv("NIM_CHAT_MODEL", "meta/llama-3.1-8b-instruct"),
        embed_model=os.getenv("NIM_EMBED_MODEL", "nvidia/nv-embedqa-e5-v5"),
        top_k=int(os.getenv("RAG_TOP_K", "3")),
        max_agent_steps=int(os.getenv("MAX_AGENT_STEPS", "4")),
    )
