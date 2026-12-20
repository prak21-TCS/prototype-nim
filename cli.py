"""Chat with the agent in your terminal:  python cli.py ACC-1001"""
import sys

from app.guardrails import InputRejected
from app.main import build_agent


def main() -> None:
    account_id = sys.argv[1] if len(sys.argv) > 1 else "ACC-1001"
    agent = build_agent()
    history: list[dict] = []
    print(f"ExampleNet care agent (account {account_id}). Type 'quit' to exit.")
    while True:
        text = input("\nYou: ").strip()
        if text.lower() in {"quit", "exit"}:
            break
        try:
            reply = agent.respond(account_id, history, text)
        except InputRejected as exc:
            print(f"[rejected] {exc}")
            continue
        print(f"\nAgent: {reply.answer}")
        print(f"  sources={reply.sources} tools={reply.tools_used}")
        history += [{"role": "user", "content": text}, {"role": "assistant", "content": reply.answer}]


if __name__ == "__main__":
    main()
