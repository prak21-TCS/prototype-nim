"""Tools the agent can call, backed by a fake telecom back office (JSON file).

Security design: the customer's account is fixed by the API session, never
chosen by the model. Tool schemas therefore take no account_id argument, so
a prompt-injected "check account 999" cannot reach another customer's data.
"""
import json
import uuid
from pathlib import Path


class TelecomBackend:
    """Stand-in for real systems (CRM, network monitoring, ACS, ITSM)."""

    def __init__(self, data_file: Path):
        data = json.loads(data_file.read_text(encoding="utf-8"))
        self.accounts = data["accounts"]
        self.outages = data["outages"]
        self.tickets: list[dict] = []

    def line_status(self, account_id: str) -> dict:
        acc = self.accounts[account_id]
        outage = self.outages.get(acc["exchange"])
        return {
            "router_online": acc["router_online"],
            "exchange": acc["exchange"],
            "known_outage": outage,  # None when the exchange is healthy
        }

    def restart_router(self, account_id: str) -> dict:
        acc = self.accounts[account_id]
        acc["router_online"] = True  # pretend the TR-069 reboot worked
        return {"result": "restart command sent; allow 2-3 minutes"}

    def create_ticket(self, account_id: str, summary: str) -> dict:
        ticket = {"ticket_id": f"TCK-{uuid.uuid4().hex[:6].upper()}", "account_id": account_id, "summary": summary}
        self.tickets.append(ticket)
        return {"ticket_id": ticket["ticket_id"], "status": "open"}

    def current_plan(self, account_id: str) -> dict:
        acc = self.accounts[account_id]
        return {"plan": acc["plan"], "monthly_price_gbp": acc["monthly_price_gbp"]}


# JSON schemas in the OpenAI "tools" format, which NIM accepts.
TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "line_status",
        "description": "Check whether the customer's router is online and whether their exchange has a known outage.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "restart_router",
        "description": "Remotely restart the customer's router. Only use after line_status shows it offline with no outage.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "create_ticket",
        "description": "Open a support ticket for an engineer when the issue cannot be fixed in chat.",
        "parameters": {"type": "object", "properties": {
            "summary": {"type": "string", "description": "One-sentence description of the problem."}},
            "required": ["summary"]}}},
    {"type": "function", "function": {
        "name": "current_plan",
        "description": "Look up the customer's current broadband plan and monthly price.",
        "parameters": {"type": "object", "properties": {}}}},
]


def run_tool(backend: TelecomBackend, account_id: str, name: str, arguments: dict) -> dict:
    """Dispatch a tool call. Unknown tools return an error instead of raising,
    so the model can recover in its next step."""
    if name == "line_status":
        return backend.line_status(account_id)
    if name == "restart_router":
        return backend.restart_router(account_id)
    if name == "create_ticket":
        return backend.create_ticket(account_id, str(arguments.get("summary", ""))[:300])
    if name == "current_plan":
        return backend.current_plan(account_id)
    return {"error": f"unknown tool {name}"}
