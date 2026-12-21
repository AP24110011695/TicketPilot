# TicketPilot: Support Ticket Triage Agent

**SkillMe Internship Program — AI Engineer Track (Week 1)**

This repository contains the Week 1 milestone for **TicketPilot**, demonstrating how an LLM moves from answering from memory to calling real Python functions (**tool calling / function calling**) using the **Google Gemini API** (`google-genai` Interactions API).

## What Is a Tool Call?

A standard LLM only generates text from its training data — it cannot look up your live orders or database. With **tool calling**, you send the model a list of function schemas (name, description, parameters) alongside the user's message. When the model needs external data, it responds with a structured `function_call` request instead of guessing. Your application executes the matching Python function, sends the result back as a `function_result`, and the model writes a grounded natural-language answer.

```mermaid
flowchart LR
    U["User Prompt\n'Status of order A123?'"] --> M1["Gemini API\n(with tool schemas)"]
    M1 -->|"function_call:\nlookup_order_status(order_id='A123')"| A["Python Glue Code\n(main.py)"]
    A --> T["Tool Function\n(tools.py)"]
    T -->|"{found: true, status: 'In Transit', ...}"| A
    A -->|"function_result\n(previous_interaction_id)"| M2["Gemini API"]
    M2 --> R["Final Grounded Answer"]
```

## Project Structure

```text
.
├── main.py             # Tool-calling loop, raw response inspection, CLI demo
├── tools.py            # lookup_order_status, lookup_customer (stretch), JSON schemas
├── requirements.txt    # google-genai and python-dotenv
├── .env.example        # Safe template for your API key
├── .gitignore          # Ensures .env and .venv are never committed
└── README.md
```

## Setup

1. **Create and activate a virtual environment** (using `uv` or standard `python`):

   ```powershell
   uv venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Get a free Gemini API key** from [Google AI Studio](https://aistudio.google.com/apikey).

3. **Create your `.env` file** from the template (never commit `.env`!):

   ```powershell
   Copy-Item .env.example .env
   ```

   Then edit `.env` and replace `your_gemini_api_key_here` with your real key.

## How to Run

Run all three default demo scenarios (known order, unknown order, and the chained customer + order stretch goal):

```powershell
python main.py
```

Run a custom question:

```powershell
python main.py --query "What's the status of order D415?"
```

Hide the raw API JSON response if you want shorter output:

```powershell
python main.py --no-raw
```

## Sample Data

- **Orders (`lookup_order_status`):** `A123` (In Transit), `A124` (Delivered), `B205` (Processing), `B206` (Delivered), `C310` (Cancelled), `D415` (Delayed).
- **Customers (`lookup_customer`, stretch goal):** `priya.sharma@example.com`, `arjun.mehta@example.com`, `maya.nair@example.com`, `rohan.verma@example.com`, `ananya.rao@example.com`.

## Week 1 Deliverables & Checklist

- [x] `lookup_order_status(order_id: str) -> dict` backed by 6 sample orders
- [x] JSON tool schema definitions wired into the Gemini Interactions API request
- [x] Glue code inspecting raw responses, executing requested tools, and returning `function_result`
- [x] Stretch goal: `lookup_customer(email: str) -> dict` with multi-round tool chaining
- [x] Unknown order ID returns `{"found": false, ...}` so the model reports it honestly
- [x] `.env` excluded via `.gitignore` (only `.env.example` is tracked)
- [x] `README.md` explaining tool calling end to end

## References

- [Gemini API Function Calling Docs](https://aistudio.google.com/docs/function-calling)
- [Groq Tool Use Docs](https://console.groq.com/docs/tool-use/overview)
