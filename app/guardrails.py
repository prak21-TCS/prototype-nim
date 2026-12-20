"""Lightweight guardrails, applied before anything reaches the model.

1. Data minimisation: card numbers, UK sort codes/account numbers and email
   addresses are masked, so they never leave our boundary in a prompt.
2. Input limits: overly long messages are rejected.

These are intentionally simple regex rules that are easy to explain and test.
NVIDIA NeMo Guardrails is the natural next step for topical and
jailbreak rails (see README, "Next steps").
"""
import re

MAX_INPUT_CHARS = 1000

_PATTERNS = [
    (re.compile(r"\b(?:\d[ -]?){13,19}\b"), "[CARD]"),
    (re.compile(r"\b\d{2}-\d{2}-\d{2}\b"), "[SORT_CODE]"),
    (re.compile(r"\b\d{8}\b"), "[ACCOUNT_NUMBER]"),
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "[EMAIL]"),
]


class InputRejected(ValueError):
    pass


def check_input(text: str) -> str:
    text = text.strip()
    if not text:
        raise InputRejected("Empty message.")
    if len(text) > MAX_INPUT_CHARS:
        raise InputRejected(f"Message too long (max {MAX_INPUT_CHARS} characters).")
    return redact(text)


def redact(text: str) -> str:
    for pattern, label in _PATTERNS:
        text = pattern.sub(label, text)
    return text
