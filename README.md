# TicketPilot: Support Ticket Triage Agent

**SkillMe Internship Program — AI Engineer Track (Weeks 1–3)**

TicketPilot is an AI support ticket triage agent built incrementally with the **Google Gemini API** (`google-genai` Interactions API + `gemini-embedding-001`).

- **Week 1:** Single tool-calling LLM request (`lookup_order_status` + stretch goal `lookup_customer`).
- **Week 2:** Multi-tool triage agent with a system prompt, 12 sample tickets (`tickets.json`), a multi-round tool-calling loop, a `max_rounds` safety cap, and human escalation (`escalate_to_human`).
- **Week 3:** RAG policy knowledge base (`policies/*.txt`), chunking + SHA-256 JSON embedding cache (`rag.py`), cosine-similarity `search_policy_docs` tool, source citations, honest `'cannot confirm'` handling, and `top_k` sensitivity comparison.

## Architecture (Week 3)

```mermaid
flowchart LR
    T["Support Ticket\n(tickets.json)"] --> A["Triage Agent Loop\n(agent.py, max_rounds=5)"]
    A -->|"search_policy_docs"| P["RAG Retriever\n(rag.py + cached vectors)"]
    P --> D["policies/*.txt\n(5 policy docs)"]
    A -->|"classify / lookup /\nrefund / escalate"| R["Tool Registry\n(tools.py)"]
    P --> A
    R --> A
    A --> O["Category + Escalated +\nPolicy Sources + Draft Reply"]
```

## Policy Knowledge Base (`policies/`)

| File | Coverage |
|---|---|
| `refund_policy.txt` | 30-day return window, processing/in-transit/delayed rules, refund timelines |
| `shipping_policy.txt` | Dispatch times, standard/express delivery windows, tracking, delays, unknown IDs |
| `escalation_policy.txt` | Mandatory Tier 2 escalation triggers, response SLAs, tone boundaries |
| `warranty_policy.txt` | 12-month limited hardware warranty, covered defects, exclusions |
| `billing_invoicing_policy.txt` | Itemized PDF receipts, pending duplicate charges, accepted payment methods |

Embeddings are generated once with `gemini-embedding-001` and cached to `policy_embeddings_cache.json` keyed by each chunk's SHA-256 hash so re-runs do not re-embed unchanged documents.

## Toolset

| Tool | Purpose |
|---|---|
| `search_policy_docs(query, top_k=3)` | Retrieves the top-k policy chunks using cosine similarity |
| `classify_ticket_category(text)` | Classifies ticket as `billing`, `shipping`, `bug`, or `other` via keyword rules |
| `lookup_order_status(order_id)` | Looks up order shipping status, carrier, tracking number, and ETA |
| `lookup_customer(email)` | Looks up customer profile and recent order IDs |
| `check_refund_eligibility(order_id)` | Checks whether an order qualifies for a refund/cancellation/return |
| `escalate_to_human(reason)` | Escalates risky/ambiguous tickets to `human_support_tier_2` |

## How to Run

### Week 3 — Policy-Grounded RAG Agent

1. **Refund ticket grounded in `refund_policy.txt` (with chunk citations):**
   ```powershell
   .\.venv\Scripts\python.exe triage.py --ticket-id T-102
   ```
2. **Unknown policy check (verifies honest `'cannot confirm'` response):**
   ```powershell
   .\.venv\Scripts\python.exe triage.py --test-unknown-policy
   ```
3. **Stretch goal — `top_k=1` vs `top_k=3` sensitivity test (and cache hit check):**
   ```powershell
   .\.venv\Scripts\python.exe triage.py --compare-top-k
   ```
4. **Full batch run over all 12 tickets:**
   ```powershell
   .\.venv\Scripts\python.exe triage.py
   ```
5. **Standalone RAG index/search check:**
   ```powershell
   .\.venv\Scripts\python.exe rag.py --query "30-day return window"
   ```

## Week 3 Checklist

- [x] 5 concrete policy documents under `policies/`
- [x] `chunk_text` + SHA-256 JSON embedding cache (`policy_embeddings_cache.json`)
- [x] `search_policy_docs(query, top_k=3)` using cosine similarity exposed as a tool
- [x] Updated system prompt instructing retrieval before policy claims
- [x] Replies include traceable `Policy Sources:` chunk IDs
- [x] `--test-unknown-policy` verifies honest `'cannot confirm'` response
- [x] Stretch goal: `--compare-top-k` comparing `top_k=1` vs `top_k=3` on 3 tricky queries
- [x] Updated README documenting the knowledge base and retrieval loop

## References

- [Gemini API Function Calling Docs](https://aistudio.google.com/docs/function-calling)
- [Groq Tool Use Docs](https://console.groq.com/docs/tool-use/overview)
