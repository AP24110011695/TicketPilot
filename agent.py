"""Multi-tool support ticket triage agent for TicketPilot (Week 2)."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from google import genai

import rag
from tools import TOOL_DECLARATIONS, TOOL_REGISTRY

logger = logging.getLogger("ticketpilot.agent")

DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_MAX_ROUNDS = 5

SYSTEM_PROMPT = """You are TicketPilot, an AI support ticket triage agent.

Your job is to read an incoming support ticket, gather all needed context using tools, ground every policy statement in retrieved policy documents, and produce a concise, traceable response.

Rules you MUST follow:
1. Always call `classify_ticket_category` with the ticket subject and body first.
2. If the ticket mentions an order ID, call `lookup_order_status` for that order.
3. If the ticket asks about a refund, cancellation, return, or double charge involving an order ID, ALWAYS call BOTH `lookup_order_status` AND `check_refund_eligibility` before replying.
4. If the ticket mentions or implies ANY policy topic (refund, return window, deadline, processing timeline, shipping time, warranty, invoice/receipt, billing charge, or escalation), ALWAYS call `search_policy_docs` before drafting your reply.
5. If the ticket has no order ID but asks about the customer's recent order and includes an email address, call `lookup_customer` first, then `lookup_order_status` for their most recent order ID.
6. Call `escalate_to_human` for legal threats, unauthorized charges/fraud, chargebacks, enterprise contract requests, or any situation you cannot safely resolve with tools.
7. NEVER invent order statuses, tracking numbers, or policy rules. If the retrieved policy chunks do NOT cover the customer's policy question, explicitly say you "cannot confirm" that policy and do NOT fabricate a rule.

Final output format (use these exact labels):
Category: <billing | shipping | bug | other>
Escalated: <yes | no>
Policy Sources: <comma-separated chunk_id values used, e.g. refund_policy#chunk-1, or none>
Draft Reply: <short, polite, grounded reply citing concrete rules from the retrieved chunks>
"""


def execute_tool_call(name: str, arguments: dict[str, Any] | None) -> dict[str, Any]:
    """Execute a registered Python tool safely by name."""
    func = TOOL_REGISTRY.get(name)
    if func is None:
        return {"error": f"Unknown tool: {name}"}

    kwargs = arguments if isinstance(arguments, dict) else {}
    try:
        return func(**kwargs)
    except TypeError as exc:
        return {"error": f"Invalid arguments for '{name}': {exc}"}


def _format_ticket_prompt(ticket: dict[str, Any]) -> str:
    """Format a ticket dictionary into the user prompt sent to the model."""
    order_id = ticket.get("order_id") or "Not provided"
    customer_email = ticket.get("customer_email") or "Not provided"
    return (
        f"Ticket ID: {ticket.get('ticket_id', 'N/A')}\n"
        f"Subject: {ticket.get('subject', '')}\n"
        f"Customer Email: {customer_email}\n"
        f"Order ID: {order_id}\n"
        f"Body: {ticket.get('body', '')}"
    )


def _extract_category(reply_text: str, tool_trace: list[dict[str, Any]]) -> str:
    """Extract the final category from the model reply, falling back to the classifier tool."""
    match = re.search(
        r"Category:\s*(billing|shipping|bug|other)", reply_text, re.IGNORECASE
    )
    if match:
        return match.group(1).lower()

    for entry in reversed(tool_trace):
        if entry["tool"] == "classify_ticket_category":
            cat = entry["result"].get("category")
            if cat:
                return str(cat).lower()

    return "other"


def triage_ticket(
    client: genai.Client,
    ticket: dict[str, Any],
    model: str = DEFAULT_MODEL,
    max_rounds: int = DEFAULT_MAX_ROUNDS,
    tools: list[dict[str, Any]] = TOOL_DECLARATIONS,
    system_instruction: str = SYSTEM_PROMPT,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run the multi-round tool-calling loop for a single support ticket."""
    ticket_id = ticket.get("ticket_id", "UNKNOWN")
    prompt = _format_ticket_prompt(ticket)
    rag.set_client(client)

    tool_trace: list[dict[str, Any]] = []
    policy_sources: list[str] = []
    escalated = False
    escalation_reason: str | None = None
    rounds_used = 0
    hit_safety_cap = False
    final_text = ""

    if verbose:
        print(f"\n[{ticket_id}] Subject: {ticket.get('subject', '')}")

    interaction = client.interactions.create(
        model=model,
        system_instruction=system_instruction,
        input=prompt,
        tools=tools,
    )

    for round_num in range(1, max_rounds + 1):
        rounds_used = round_num
        steps = getattr(interaction, "steps", None) or []
        function_calls = [
            step for step in steps if getattr(step, "type", None) == "function_call"
        ]

        if not function_calls:
            final_text = getattr(interaction, "output_text", None) or ""
            break

        function_results: list[dict[str, Any]] = []
        for fc in function_calls:
            tool_name = fc.name
            tool_args = dict(fc.arguments) if getattr(fc, "arguments", None) else {}
            result = execute_tool_call(tool_name, tool_args)

            tool_trace.append(
                {
                    "round": round_num,
                    "tool": tool_name,
                    "args": tool_args,
                    "result": result,
                }
            )

            if tool_name == "escalate_to_human" and result.get("escalated"):
                escalated = True
                escalation_reason = result.get("reason")
            elif tool_name == "search_policy_docs":
                for item in result.get("results", []):
                    cid = item.get("chunk_id")
                    if cid and cid not in policy_sources:
                        policy_sources.append(cid)

            if verbose:
                if tool_name == "search_policy_docs":
                    retrieved = [
                        f"{r.get('chunk_id')} ({r.get('score')})"
                        for r in result.get("results", [])
                    ]
                    cache_stats = result.get("cache_stats", {})
                    print(
                        f"  [Round {round_num}] search_policy_docs({json.dumps(tool_args)}) "
                        f"-> {retrieved} [cache hits={cache_stats.get('cache_hits', 0)}, "
                        f"misses={cache_stats.get('cache_misses', 0)}]"
                    )
                else:
                    print(
                        f"  [Round {round_num}] {tool_name}({json.dumps(tool_args)}) "
                        f"-> {json.dumps(result)}"
                    )

            function_results.append(
                {
                    "type": "function_result",
                    "name": tool_name,
                    "call_id": fc.id,
                    "result": [{"type": "text", "text": json.dumps(result)}],
                }
            )

        if round_num == max_rounds:
            hit_safety_cap = True
            logger.warning(
                "Safety cap reached (%d rounds) for ticket %s. Stopping loop.",
                max_rounds,
                ticket_id,
            )
            if verbose:
                print(
                    f"  [WARNING] Safety cap reached ({max_rounds} tool-call rounds) "
                    f"for {ticket_id}. Stopping loop safely."
                )
            final_text = (
                "Category: other\n"
                "Escalated: yes\n"
                "Draft Reply: This ticket hit our automated triage safety cap and has been "
                "escalated to a human support specialist for manual review."
            )
            escalated = True
            escalation_reason = f"Reached max tool-call safety cap ({max_rounds} rounds)"
            break

        interaction = client.interactions.create(
            model=model,
            system_instruction=system_instruction,
            input=function_results,
            tools=tools,
            previous_interaction_id=interaction.id,
        )

    category = _extract_category(final_text, tool_trace)

    return {
        "ticket_id": ticket_id,
        "subject": ticket.get("subject", ""),
        "category": category,
        "tools_called": [entry["tool"] for entry in tool_trace],
        "policy_sources": policy_sources,
        "tool_trace": tool_trace,
        "escalated": escalated,
        "escalation_reason": escalation_reason,
        "rounds_used": rounds_used,
        "hit_safety_cap": hit_safety_cap,
        "draft_reply": final_text.strip(),
    }
