"""Retrieval-Augmented Generation: a deliberately small, readable vector store.

Documents are split into paragraph-sized chunks, embedded once at start-up,
and kept in memory as a normalised numpy matrix. Retrieval is a single
matrix-vector product (cosine similarity). For a few hundred chunks this is
fast and has no extra infrastructure; a real deployment would swap in a
vector database (pgvector, Milvus) behind the same `search` method.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Chunk:
    source: str
    text: str


def load_chunks(folder: Path, max_chars: int = 800) -> list[Chunk]:
    """Split each markdown file on blank lines, merging small paragraphs."""
    chunks: list[Chunk] = []
    for path in sorted(folder.glob("*.md")):
        buffer = ""
        for para in path.read_text(encoding="utf-8").split("\n\n"):
            para = para.strip()
            if not para:
                continue
            if buffer and len(buffer) + len(para) > max_chars:
                chunks.append(Chunk(path.name, buffer))
                buffer = ""
            buffer = f"{buffer}\n\n{para}".strip()
        if buffer:
            chunks.append(Chunk(path.name, buffer))
    return chunks


class KnowledgeBase:
    def __init__(self, client, chunks: list[Chunk]):
        self.client = client
        self.chunks = chunks
        vectors = np.array(client.embed([c.text for c in chunks], input_type="passage"), dtype=np.float32)
        self.matrix = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def search(self, query: str, top_k: int = 3) -> list[Chunk]:
        q = np.array(self.client.embed([query], input_type="query")[0], dtype=np.float32)
        q /= np.linalg.norm(q)
        scores = self.matrix @ q
        best = np.argsort(scores)[::-1][:top_k]
        return [self.chunks[i] for i in best]
