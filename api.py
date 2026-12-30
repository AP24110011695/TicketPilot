"""FastAPI service wrapping the TicketPilot triage agent (Week 4).

Endpoints:
  GET  /health         - Simple liveness check
  POST /triage         - Triage a single support ticket with validation & guardrails
  POST /triage/batch   - Stretch goal: triage a batch of tickets with latency metrics
"""

from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from google import genai
from pydantic import BaseModel, Field, field_validator

from agent import DEFAULT_MAX_ROUNDS, DEFAULT_MODEL, triage_ticket

load_dotenv()
logger = logging.getLogger("ticketpilot.api")

LOG_FILE = Path(__file__).parent / "triage_requests.jsonl"

app = FastAPI(
    title="TicketPilot API",
    description="Support ticket triage agent with RAG policy grounding, evals, and guardrails.",
    version="1.0.0",
)

# Optional injectable client for tests
_CLIENT_OVERRIDE: genai.Client | None = None


def set_client_override(client: genai.Client | None) -> None:
    """Allow tests to inject a mock Gemini client."""
    global _CLIENT_OVERRIDE
    _CLIENT_OVERRIDE = client


def _get_gemini_client() -> genai.Client:
    if _CLIENT_OVERRIDE is not None:
        return _CLIENT_OVERRIDE
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        raise RuntimeError(
            "GEMINI_API_KEY is not configured. Set it in .env before calling /triage."
        )
    return genai.Client(api_key=api_key)


def _log_triage_request(result: dict[str, Any], latency_ms: float) -> None:
    """Append a structured audit log line to triage_requests.jsonl."""
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "ticket_id": result.get("ticket_id"),
        "category": result.get("category"),
        "tools_called": result.get("tools_called", []),
        "policy_sources": result.get("policy_sources", []),
        "escalated": result.get("escalated", False),
        "guardrail_triggered": result.get("guardrail_triggered", False),
        "latency_ms": round(latency_ms, 2),
    }
    try:
        with LOG_FILE.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
    except OSError as exc:
        logger.warning("Failed to write triage log: %s", exc)


class TicketRequest(BaseModel):
    ticket_id: str = Field(default="API-TICKET", description="Optional ticket identifier.")
    subject: str = Field(..., min_length=1, description="Non-empty ticket subject.")
    body: str = Field(..., min_length=1, description="Non-empty ticket body.")
    customer_email: str | None = Field(default=None, description="Customer email address.")
    order_id: str | None = Field(default=None, description="Optional order ID.")

    @field_validator("subject", "body")
    @classmethod
    def reject_blank_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be empty or whitespace only.")
        return cleaned


class TriageResponse(BaseModel):
    ticket_id: str
    category: str
    draft_reply: str
    tools_called: list[str]
    policy_sources: list[str]
    escalated: bool
    escalation_reason: str | None = None
    guardrail_triggered: bool = False
    guardrail_reason: str | None = None
    rounds_used: int
    hit_safety_cap: bool
    latency_ms: float


class BatchTicketRequest(BaseModel):
    tickets: list[TicketRequest] = Field(..., min_length=1, max_length=20)


class BatchTriageResponse(BaseModel):
    total_tickets: int
    total_latency_ms: float
    results: list[TriageResponse]


def _run_single_triage(payload: TicketRequest) -> TriageResponse:
    """Thin shared wrapper calling the real agent.triage_ticket path."""
    start = time.perf_counter()
    try:
        client = _get_gemini_client()
        model = os.getenv("GEMINI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
        result = triage_ticket(
            client=client,
            ticket=payload.model_dump(),
            model=model,
            max_rounds=DEFAULT_MAX_ROUNDS,
            verbose=False,
        )
    except TimeoutError as exc:
        logger.error("Agent timeout for %s: %s", payload.ticket_id, exc)
        raise HTTPException(
            status_code=504,
            detail=f"Triage agent timed out while processing ticket '{payload.ticket_id}'.",
        ) from exc
    except RuntimeError as exc:
        logger.error("Runtime error for %s: %s", payload.ticket_id, exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected agent error for %s", payload.ticket_id)
        raise HTTPException(
            status_code=502,
            detail=f"Triage agent failed safely: {type(exc).__name__}: {exc}",
        ) from exc

    latency_ms = (time.perf_counter() - start) * 1000
    _log_triage_request(result, latency_ms=latency_ms)

    return TriageResponse(
        ticket_id=result["ticket_id"],
        category=result["category"],
        draft_reply=result["draft_reply"],
        tools_called=result["tools_called"],
        policy_sources=result.get("policy_sources", []),
        escalated=result["escalated"],
        escalation_reason=result.get("escalation_reason"),
        guardrail_triggered=result.get("guardrail_triggered", False),
        guardrail_reason=result.get("guardrail_reason"),
        rounds_used=result["rounds_used"],
        hit_safety_cap=result["hit_safety_cap"],
        latency_ms=round(latency_ms, 2),
    )


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "ticketpilot"}


@app.post("/triage", response_model=TriageResponse)
def triage_endpoint(ticket: TicketRequest) -> TriageResponse:
    return _run_single_triage(ticket)


@app.post("/triage/batch", response_model=BatchTriageResponse)
def triage_batch_endpoint(batch: BatchTicketRequest) -> BatchTriageResponse:
    """Stretch goal: triage multiple tickets and report per-ticket and total latency."""
    start = time.perf_counter()
    results = [_run_single_triage(item) for item in batch.tickets]
    total_ms = (time.perf_counter() - start) * 1000
    return BatchTriageResponse(
        total_tickets=len(results),
        total_latency_ms=round(total_ms, 2),
        results=results,
    )


@app.exception_handler(Exception)
def fallback_exception_handler(_, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled API exception: %s", exc)
    return JSONResponse(
        status_code=500,
        content={"error": "Internal service error", "detail": type(exc).__name__},
    )
