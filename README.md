# TicketPilot: Support Ticket Triage Agent

**SkillMe Internship Program — AI Engineer Track (Weeks 1–4)**

TicketPilot is an end-to-end AI support ticket triage agent built with the **Google Gemini API** (`google-genai` Interactions API + `gemini-embedding-001`), **RAG policy grounding**, **FastAPI**, **automated evaluations**, and **safety guardrails**.

- **Week 1:** Single tool-calling LLM request (`lookup_order_status` + stretch goal `lookup_customer`).
- **Week 2:** Multi-tool triage agent with a system prompt, 12 sample tickets (`tickets.json`), a multi-round tool-calling loop, a `max_rounds` safety cap, and human escalation (`escalate_to_human`).
- **Week 3:** RAG policy knowledge base (`policies/*.txt`), chunking + SHA-256 JSON embedding cache (`rag.py`), cosine-similarity `search_policy_docs` tool, source citations, honest `'cannot confirm'` handling, and `top_k` sensitivity comparison.
- **Week 4:** FastAPI `POST /triage` and `POST /triage/batch` endpoints (`api.py`), input validation, safe error handling, structured audit logging (`triage_requests.jsonl`), low-confidence/ungrounded guardrails (`agent.py`), and a 12-ticket evaluation suite (`eval_tickets.json` + `evaluate.py`).

## Architecture (Full System)

```mermaid
flowchart LR
    C["Client / evaluate.py"] -->|"POST /triage\nor /triage/batch"| API["FastAPI Service\n(api.py)"]
    API --> A["Triage Agent + Guardrails\n(agent.py)"]
    A -->|"search_policy_docs"| P["RAG Retriever\n(rag.py + cached vectors)"]
    P --> D["policies/*.txt\n(5 policy docs)"]
    A -->|"classify / lookup /\nrefund / escalate"| R["Tool Registry\n(tools.py)"]
    API --> L["Audit Log\n(triage_requests.jsonl)"]
```

## Project Structure

```text
.
├── api.py                 # Week 4: FastAPI /health, /triage, and /triage/batch
├── evaluate.py            # Week 4: Evaluation runner calling POST /triage
├── eval_tickets.json      # Week 4: 12 labeled ground-truth eval tickets
├── agent.py               # Multi-round loop, system prompt, and guardrails
├── rag.py                 # Chunking, SHA-256 embedding cache, cosine search
├── tools.py               # Shared tools & Gemini function declarations
├── triage.py              # CLI batch runner, safety-cap, unknown-policy, top_k tests
├── main.py                # Week 1 single/chained tool-calling demo
├── tickets.json           # 12 sample support tickets
├── policies/              # 5 company policy .txt documents
├── requirements.txt       # Dependencies (google-genai, fastapi, uvicorn, etc.)
└── README.md
```

## Setup

1. **Create & activate a virtual environment:**
   ```powershell
   uv venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
2. **Configure your API key:**
   ```powershell
   Copy-Item .env.example .env
   ```
   Set `GEMINI_API_KEY` inside `.env` (get a free key at [Google AI Studio](https://aistudio.google.com/apikey)).

## How to Run (Week 4)

### 1. Start the FastAPI server
```powershell
.\.venv\Scripts\python.exe -m uvicorn api:app --reload
```
Interactive Swagger docs are available at `http://127.0.0.1:8000/docs`.

### 2. Send a real ticket to `POST /triage`
```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/triage -ContentType "application/json" -Body '{"ticket_id":"T-102","subject":"Refund for delayed order","body":"My order D415 is delayed due to weather. Am I eligible for a refund?","customer_email":"ananya.rao@example.com","order_id":"D415"}'
```

### 3. Test input validation (empty body returns HTTP 422, not 500)
```powershell
curl.exe -i -X POST http://127.0.0.1:8000/triage -H "Content-Type: application/json" -d "{\"subject\":\"\",\"body\":\"\"}"
```

### 4. Run the evaluation suite (12 ground-truth tickets)
```powershell
.\.venv\Scripts\python.exe evaluate.py
```
`evaluate.py` calls the exact `POST /triage` route using FastAPI's `TestClient`, checks category, retrieved policy topic, and escalation expectations, and reports overall accuracy.

### 5. Stretch goal — `POST /triage/batch`
Send multiple tickets in one request to measure per-ticket and total latency:
```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/triage/batch -ContentType "application/json" -Body '{"tickets":[{"ticket_id":"B-1","subject":"Order status","body":"Where is order A123?","order_id":"A123"},{"ticket_id":"B-2","subject":"App crash","body":"Login crashes with 500 error."}]}'
```

## Guardrails

`apply_guardrails()` in [agent.py](agent.py) forces `escalate_to_human` whenever:
1. **Zero tools on a policy ticket:** A policy-sensitive ticket receives no tool calls.
2. **Ungrounded policy reply:** A policy-sensitive ticket is answered without consulting `search_policy_docs`.
3. **Low-confidence classification:** The ticket is classified as `other` with no matched keywords.

Every `/triage` request is logged (timestamp, `ticket_id`, `category`, `tools_called`, `policy_sources`, `escalated`, `guardrail_triggered`, `latency_ms`) to `triage_requests.jsonl`.

## Known Limitations

- Orders and customers are backed by small in-memory dictionaries rather than a real database.
- `classify_ticket_category` uses keyword matching, so multi-topic tickets (e.g., delayed shipment + refund request) can tie between `billing` and `shipping`.
- Free-tier Gemini API rate limits may throttle rapid sequential batch runs (`evaluate.py`).
- No authentication or persistent rate limiting is configured on the local FastAPI server yet.

## Week 4 Checklist

- [x] `POST /triage` endpoint wrapping `agent.triage_ticket`
- [x] Input validation (HTTP 422 on empty/blank subject or body) and safe `try/except` error responses (502/503/504)
- [x] `eval_tickets.json` with 12 labeled tickets + `evaluate.py` reporting pass/fail and accuracy %
- [x] Guardrails escalating low-confidence or ungrounded policy decisions
- [x] Request logging to `triage_requests.jsonl`
- [x] Stretch goal: `POST /triage/batch` with per-ticket and total latency
- [x] Full README covering setup, API usage, evals, guardrails, and limitations
