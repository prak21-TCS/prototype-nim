"""HTTP API (FastAPI).

POST /chat  {"account_id": "...", "message": "...", "history": [...]}
GET  /health

In production the account_id would come from an authenticated session
(e.g. a verified WhatsApp number or a login token), not the request body.
It is in the body here only to keep the demo simple.
"""
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .agent import CareAgent
from .config import load_settings
from .guardrails import InputRejected
from .knowledge import KnowledgeBase, load_chunks
from .nim_client import NimClient
from .tools import TelecomBackend

DATA = Path(__file__).resolve().parent.parent / "data"


class ChatRequest(BaseModel):
    account_id: str
    message: str
    history: list[dict] = []


def build_agent(client=None) -> CareAgent:
    settings = load_settings()
    client = client or NimClient(settings)
    knowledge = KnowledgeBase(client, load_chunks(DATA / "knowledge"))
    backend = TelecomBackend(DATA / "accounts.json")
    return CareAgent(client, knowledge, backend, settings.top_k, settings.max_agent_steps)


def create_app(agent: CareAgent | None = None) -> FastAPI:
    app = FastAPI(title="Prototype NIM: telecom care agent")
    state = {"agent": agent}

    def get_agent() -> CareAgent:
        if state["agent"] is None:  # built lazily so /health works without a key
            state["agent"] = build_agent()
        return state["agent"]

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/chat")
    def chat(req: ChatRequest):
        agent = get_agent()
        if req.account_id not in agent.backend.accounts:
            raise HTTPException(404, "Unknown account")
        try:
            reply = agent.respond(req.account_id, req.history[-10:], req.message)
        except InputRejected as exc:
            raise HTTPException(400, str(exc))
        return {"answer": reply.answer, "sources": reply.sources, "tools_used": reply.tools_used}

    return app


app = create_app()
