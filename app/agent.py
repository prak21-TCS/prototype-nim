"""The agent loop: retrieve context, let the model call tools, return an answer.

Each turn:
  1. Guardrails clean the customer's message.
  2. RAG retrieves the most relevant help-centre passages.
  3. The model sees the system prompt, the passages and the conversation, and
     either answers or asks to call tools.
  4. We run the tools and feed results back, up to `max_steps` times.
The reply includes a trace (sources and tools used) for transparency and
debugging, which matters for auditability in regulated or public-sector use.
"""
import json
from dataclasses import dataclass, field

from .guardrails import check_input
from .knowledge import KnowledgeBase
from .tools import TOOL_SCHEMAS, TelecomBackend, run_tool

SYSTEM_PROMPT = """You are the customer-care assistant for ExampleNet, a fictional UK broadband provider.
Rules:
- Answer using the help-centre passages provided and the results of your tools. If neither covers it, say so and offer a ticket.
- For connection problems: call line_status first. If there is a known outage, explain it and do not restart.
  If the router is offline and there is no outage, offer a restart. If that does not fix it, create a ticket.
- Never invent prices, ticket numbers or outage details.
- Be brief, friendly and plain-spoken."""

FALLBACK_REPLY = "Sorry, I couldn't complete that. I've kept your details; please try again or ask for a ticket."


@dataclass
class AgentReply:
    answer: str
    sources: list[str] = field(default_factory=list)
    tools_used: list[str] = field(default_factory=list)


class CareAgent:
    def __init__(self, client, knowledge: KnowledgeBase, backend: TelecomBackend, top_k: int = 3, max_steps: int = 4):
        self.client = client
        self.knowledge = knowledge
        self.backend = backend
        self.top_k = top_k
        self.max_steps = max_steps

    def respond(self, account_id: str, history: list[dict], user_message: str) -> AgentReply:
        message = check_input(user_message)
        passages = self.knowledge.search(message, self.top_k)
        context = "\n\n".join(f"[{p.source}]\n{p.text}" for p in passages)

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "system", "content": f"Help-centre passages:\n{context}"},
            *history,
            {"role": "user", "content": message},
        ]
        reply = AgentReply(answer=FALLBACK_REPLY, sources=sorted({p.source for p in passages}))

        for _ in range(self.max_steps):
            msg = self.client.chat(messages, tools=TOOL_SCHEMAS)
            if not msg.tool_calls:
                reply.answer = (msg.content or "").strip() or FALLBACK_REPLY
                return reply

            # Record the assistant's tool request, then each tool's result.
            messages.append({
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {"id": c.id, "type": "function", "function": {"name": c.function.name, "arguments": c.function.arguments}}
                    for c in msg.tool_calls
                ],
            })
            for call in msg.tool_calls:
                try:
                    args = json.loads(call.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                result = run_tool(self.backend, account_id, call.function.name, args)
                reply.tools_used.append(call.function.name)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)})

        return reply  # step limit reached: safe fallback, no endless loops
