# TicketPilot: Support Ticket Triage Agent

**SkillMe Internship Program — AI Engineer Track (Weeks 1 & 2)**

TicketPilot is an AI support ticket triage agent built step-by-step using the **Google Gemini API** (`google-genai` Interactions API).

- **Week 1:** Single tool-calling LLM request (`lookup_order_status` + stretch goal `lookup_customer`).
- **Week 2:** Multi-tool triage agent with a system prompt, 12 sample tickets (`tickets.json`), a multi-round tool-calling loop, a `max_rounds` safety cap, and human escalation (`escalate_to_human`).

## Architecture (Week 2)

```mermaid
flowchart LR
    T["Support Ticket\n(tickets.json)"] --> A["Triage Agent Loop\n(agent.py, max_rounds=5)"]
    A -->|"classify / lookup /\nrefund / escalate"| R["Tool Registry\n(tools.py)"]
    R -->|"function_result"| A
    A -->|"cap hit OR\nno more tool calls"| O["Category + Escalated\n+ Draft Reply"]
```

## Toolset

| Tool | Purpose |
|---|---|
| `classify_ticket_category(text)` | Classifies ticket as `billing`, `shipping`, `bug`, or `other` via keyword rules |
| `lookup_order_status(order_id)` | Looks up order shipping status, carrier, tracking number, and ETA |
| `lookup_customer(email)` | Looks up customer profile and recent order IDs |
| `check_refund_eligibility(order_id)` | Checks whether an order qualifies for a refund/cancellation/return |
| `escalate_to_human(reason)` | *(Stretch goal)* Escalates risky/ambiguous tickets to a human specialist |

## Project Structure

```text
.
├── main.py             # Week 1: single/chained tool-calling demo
├── triage.py           # Week 2: batch triage runner + safety-cap verification
├── agent.py            # Week 2: multi-round tool-calling loop & system prompt
├── tools.py            # Shared tool implementations & Gemini JSON schemas
├── tickets.json        # 12 sample support tickets (billing, shipping, bug, other)
├── requirements.txt    # google-genai and python-dotenv
├── .env.example        # Safe template for your API key
├── .gitignore          # Excludes .env, .venv, and local screenshots
└── README.md
```

## Setup

1. Create & activate a virtual environment (already present if continuing from Week 1):
   ```powershell
   uv venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env` and add your free key from [Google AI Studio](https://aistudio.google.com/apikey).

## How to Run

### Week 2 — Multi-Tool Triage Agent

Run the full batch over all 12 tickets in `tickets.json` (uses `gemini-3.5-flash-lite` by default for fast responses):
```powershell
.\.venv\Scripts\python.exe triage.py
```

Run a single multi-tool ticket (e.g. delayed order refund request `T-102`):
```powershell
.\.venv\Scripts\python.exe triage.py --ticket-id T-102
```

Verify the safety cap stops a deliberately confusing ticket:
```powershell
.\.venv\Scripts\python.exe triage.py --test-safety-cap --max-rounds 3
```

### Week 1 — Single Tool-Calling Demo
```powershell
.\.venv\Scripts\python.exe main.py --no-raw --model gemini-3.5-flash-lite --query "What's the status of order A123?"
```

## Week 2 Checklist

- [x] `tickets.json` with 12 realistic support tickets
- [x] `classify_ticket_category`, `check_refund_eligibility`, and `lookup_order_status` wired into the agent
- [x] Stretch goal: `escalate_to_human(reason)` with batch escalation count
- [x] Explicit system prompt guiding tool selection & grounding
- [x] Multi-round tool-calling loop with logged tool calls and `max_rounds` safety cap
- [x] `--test-safety-cap` verification command
- [x] Updated README documenting the toolset and loop

## References

- [Gemini API Function Calling Docs](https://aistudio.google.com/docs/function-calling)
- [Groq Tool Use Docs](https://console.groq.com/docs/tool-use/overview)

## Internship

This project was built during the remote [AI engineer internship](https://www.skill-me-intern.in/internships/ai-engineer?utm_source=github&utm_medium=readme&utm_campaign=project_readme) at [SkillMe](https://www.skill-me-intern.in/?utm_source=github&utm_medium=readme). Each weekly milestone was reviewed and approved by the SkillMe team.

[![SkillMe AI engineer internship](https://img.shields.io/static/v1?label=SkillMe&message=AI%20engineer%20internship&color=4f46e5)](https://www.skill-me-intern.in/portfolio.html?student_id=3786)

Verified Proof of Work: https://www.skill-me-intern.in/portfolio.html?student_id=3786
