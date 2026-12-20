# Prototype NIM: telecom customer-care agent

A small, readable **RAG + tool-calling agent** for broadband customer care, built on **NVIDIA NIM**.
It answers questions from a help centre, checks a customer's line, restarts their router and opens
tickets, and it runs unchanged against **NVIDIA's hosted API** or **self-hosted NIM containers
inside your own network**.

> All data here is fictional. "ExampleNet" is not a real company.

## Why this project

Many organisations, especially in the public sector and regulated industries, want generative AI
but cannot send citizen or customer data to a third-party cloud. This prototype shows one way to
design for that from day one:

- **One switch for sovereignty.** The model endpoint is a single setting (`NIM_BASE_URL`). Prototype
  on build.nvidia.com, then point the same code at NIM containers on your own GPUs.
- **The model cannot choose whose data it sees.** The customer's account comes from the session,
  not from the model, so a prompt injection cannot reach another customer's records.
- **Sensitive data is masked before it leaves.** Card numbers, sort codes, account numbers and
  emails are redacted from messages before any model call.
- **Every answer is traceable.** Replies list the help-centre sources and tools used.

## Architecture

```mermaid
flowchart LR
    U[Customer] -->|POST /chat| API[FastAPI]
    API --> G[Guardrails<br/>mask PII, limit input]
    G --> A[Agent loop]
    A -->|embed query| E[NIM embedding<br/>nv-embedqa-e5-v5]
    A -->|top-k passages| KB[(Help-centre<br/>vector index)]
    A -->|chat + tools| L[NIM LLM<br/>llama-3.1-8b-instruct]
    A -->|tool calls| T[Telecom back office<br/>line status, router restart,<br/>tickets, plans]
    T -.->|results| A
    A -->|answer + sources + tools used| API
```

**Agent loop** (`app/agent.py`): retrieve passages → model answers or requests tools → run tools,
feed results back → repeat up to `MAX_AGENT_STEPS`, then return a safe fallback (no endless loops).

| File | Purpose |
|---|---|
| `app/nim_client.py` | NIM via the OpenAI-compatible API (chat + embeddings) |
| `app/knowledge.py` | Chunking and an in-memory cosine-similarity vector index |
| `app/tools.py` | Tool schemas and a fake back office (line status, restart, tickets, plans) |
| `app/guardrails.py` | PII masking and input limits |
| `app/agent.py` | The RAG + tool-calling loop |
| `app/main.py` | FastAPI `/chat` and `/health` |
| `cli.py` | Chat in the terminal |
| `tests/` | Offline tests with a fake NIM client (no key needed) |

## Quick start (hosted NIM)

1. Get a free API key at [build.nvidia.com](https://build.nvidia.com).
2. Set up:
   ```bash
   python -m venv .venv && source .venv/bin/activate
   pip install -r requirements-dev.txt
   cp .env.example .env        # then put your key in .env
   set -a && source .env && set +a
   ```
3. Chat in the terminal (`ACC-1001` has a router offline; `ACC-1002` is in an outage area):
   ```bash
   python cli.py ACC-1001
   ```
4. Or run the API:
   ```bash
   uvicorn app.main:app --port 8080
   curl -s localhost:8080/chat -H 'content-type: application/json' \
     -d '{"account_id":"ACC-1002","message":"My internet is down"}'
   ```

Try: *"My internet is down"*, *"How much is Fibre 500?"*, *"Can I get compensation?"*,
*"I'm moving house next month"*.

## Run the tests

```bash
pytest -q
```

The tests replace NIM with a deterministic fake, so they run in CI without a key. They cover
retrieval, the fault-handling flow, outage handling, account isolation, the step limit,
PII masking and the HTTP API.

## Docker and Kubernetes

```bash
docker compose up --build                          # agent + hosted NIM
docker compose --profile self-hosted up --build    # also runs NIM containers on your GPU
kubectl apply -f k8s/                              # Deployment, Service, ConfigMap
```

Self-hosted mode needs an NVIDIA GPU, the NVIDIA Container Toolkit and an NGC API key. In
Kubernetes, the NIM models can be deployed with NVIDIA's NIM Operator or Helm charts; the agent
only needs the in-cluster URLs in its ConfigMap (see `k8s/deployment.yaml`).

## Design decisions

- **Plain OpenAI SDK, no framework.** NIM is OpenAI-compatible, so the core logic is about 100
  lines that are easy to read, test and audit. LangChain or LlamaIndex would fit for larger builds.
- **In-memory vector index.** Enough for a few hundred passages with zero infrastructure. Swap in
  pgvector or Milvus behind `KnowledgeBase.search` for production scale.
- **Tools take no account argument.** Authorisation is enforced in code, not trusted to the model.
- **Bounded agent loop.** A step limit and fallback reply keep cost and latency predictable.

## Limitations

This is a prototype, not a production system: the back office is a JSON file, the vector index
is rebuilt at start-up, and the guardrails are simple regex rules. Tool-calling quality depends
on the chosen model; check the model's NIM documentation for tool-calling support.

## Next steps

- NVIDIA NeMo Guardrails for topical, jailbreak and output-moderation rails
- Evaluation set (expected tool calls and answers) run in CI against a live model
- Persistent vector store and streaming responses
- Voice channel (ASR/TTS) for IVR use cases

## Author

Prakash Purohit, AI Solutions Architect.
[LinkedIn](https://www.linkedin.com/in/prakash-purohit-65569351/)

## Licence

MIT
