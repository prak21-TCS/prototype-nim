"""Offline stand-ins for NIM so the tests run in CI without a key or network."""
import hashlib
import json
from types import SimpleNamespace

import numpy as np


class FakeClient:
    """Embeds with hashed bag-of-words; chat replays a scripted list of turns."""

    def __init__(self, script=None):
        self.script = list(script or [])
        self.chat_calls: list[list[dict]] = []

    def embed(self, texts, input_type):
        vectors = []
        for text in texts:
            v = np.zeros(256, dtype=np.float32)
            for word in text.lower().split():
                v[int(hashlib.md5(word.strip(".,?!").encode()).hexdigest(), 16) % 256] += 1
            vectors.append((v + 1e-6).tolist())
        return vectors

    def chat(self, messages, tools=None):
        self.chat_calls.append(messages)
        return self.script.pop(0) if self.script else answer("(no script left)")


def answer(text):
    return SimpleNamespace(content=text, tool_calls=None)


def tool_call(name, arguments=None, call_id="call_1"):
    fn = SimpleNamespace(name=name, arguments=json.dumps(arguments or {}))
    return SimpleNamespace(content="", tool_calls=[SimpleNamespace(id=call_id, function=fn)])
