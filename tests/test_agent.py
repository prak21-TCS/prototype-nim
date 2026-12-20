import json

from fastapi.testclient import TestClient

from app.agent import FALLBACK_REPLY
from app.guardrails import check_input
from app.knowledge import load_chunks
from app.main import DATA, build_agent, create_app
from tests.fakes import FakeClient, answer, tool_call


def test_retrieval_finds_relevant_passage():
    agent = build_agent(FakeClient())
    top = agent.knowledge.search("how much does fibre 500 cost a month", top_k=1)
    assert top[0].source == "plans.md"


def test_chunks_load_from_every_document():
    sources = {c.source for c in load_chunks(DATA / "knowledge")}
    assert sources == {"plans.md", "faults.md", "policies.md"}


def test_plain_answer_without_tools():
    agent = build_agent(FakeClient([answer("Fibre 500 is £38 a month.")]))
    reply = agent.respond("ACC-1003", [], "How much is Fibre 500?")
    assert reply.answer == "Fibre 500 is £38 a month."
    assert reply.tools_used == []


def test_fault_flow_checks_line_then_restarts():
    client = FakeClient([tool_call("line_status"), tool_call("restart_router", call_id="c2"), answer("Restarted.")])
    agent = build_agent(client)
    reply = agent.respond("ACC-1001", [], "My internet is down")
    assert reply.tools_used == ["line_status", "restart_router"]
    # The model saw the real tool result: router offline, no outage.
    tool_msgs = [m for m in client.chat_calls[-1] if m["role"] == "tool"]
    first = json.loads(tool_msgs[0]["content"])
    assert first["router_online"] is False and first["known_outage"] is None
    assert agent.backend.accounts["ACC-1001"]["router_online"] is True


def test_outage_is_reported_from_backend():
    client = FakeClient([tool_call("line_status"), answer("There is an outage.")])
    agent = build_agent(client)
    agent.respond("ACC-1002", [], "No internet")
    tool_msg = [m for m in client.chat_calls[-1] if m["role"] == "tool"][0]
    assert json.loads(tool_msg["content"])["known_outage"]["estimated_fix"] == "today 18:00"


def test_ticket_is_created_for_the_session_account_only():
    client = FakeClient([tool_call("create_ticket", {"summary": "No sync", "account_id": "ACC-1003"}), answer("Ticket open.")])
    agent = build_agent(client)
    agent.respond("ACC-1001", [], "Still broken, please send an engineer")
    # The model tried to pass another account; the session account wins.
    assert agent.backend.tickets[0]["account_id"] == "ACC-1001"


def test_step_limit_returns_safe_fallback():
    client = FakeClient([tool_call("line_status", call_id=f"c{i}") for i in range(10)])
    agent = build_agent(client)
    reply = agent.respond("ACC-1001", [], "loop forever")
    assert reply.answer == FALLBACK_REPLY
    assert len(client.chat_calls) == agent.max_steps


def test_guardrails_mask_sensitive_data():
    cleaned = check_input("card 4111 1111 1111 1111, sort code 12-34-56, email me at a.b@example.com")
    assert "4111" not in cleaned and "12-34-56" not in cleaned and "example.com" not in cleaned


def test_api_endpoints():
    app = create_app(build_agent(FakeClient([answer("Hello!")])))
    http = TestClient(app)
    assert http.get("/health").json() == {"status": "ok"}
    ok = http.post("/chat", json={"account_id": "ACC-1003", "message": "hi"})
    assert ok.status_code == 200 and ok.json()["answer"] == "Hello!"
    assert http.post("/chat", json={"account_id": "NOPE", "message": "hi"}).status_code == 404
    assert http.post("/chat", json={"account_id": "ACC-1003", "message": "x" * 2000}).status_code == 400
