"""Evaluation suite for TicketPilot (Week 4).

Runs every ticket in `eval_tickets.json` through the FastAPI `POST /triage`
endpoint (using TestClient so it exercises the exact production code path
without needing a separate server process), checks category, policy citation,
and escalation expectations, and prints a pass/fail summary with accuracy.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

import api

EVAL_PATH = Path(__file__).parent / "eval_tickets.json"


def load_eval_tickets(path: Path = EVAL_PATH) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def evaluate_ticket_result(
    expected: dict[str, Any], actual: dict[str, Any]
) -> tuple[bool, list[str]]:
    """Compare one /triage response against its ground-truth eval record."""
    issues: list[str] = []

    exp_cat = expected.get("expected_category")
    act_cat = actual.get("category")
    if exp_cat and act_cat != exp_cat:
        issues.append(f"category={act_cat} (expected {exp_cat})")

    exp_policy = expected.get("expected_policy_topic")
    policy_sources = actual.get("policy_sources", [])
    if exp_policy:
        if not any(exp_policy in src for src in policy_sources):
            issues.append(
                f"missing policy '{exp_policy}' in sources={policy_sources}"
            )

    exp_esc = expected.get("expected_escalated")
    act_esc = bool(actual.get("escalated"))
    if exp_esc is not None and act_esc != exp_esc:
        issues.append(f"escalated={act_esc} (expected {exp_esc})")

    return len(issues) == 0, issues


def run_evaluation(limit: int | None = None) -> int:
    tickets = load_eval_tickets()
    if limit is not None:
        tickets = tickets[:limit]

    client = TestClient(api.app)
    passed = 0
    total = len(tickets)
    failures: list[tuple[str, list[str]]] = []

    print(f"TicketPilot Evaluation Suite | Running {total} eval ticket(s) via POST /triage", flush=True)
    print("=" * 72, flush=True)

    for idx, ticket in enumerate(tickets, start=1):
        print(f"  ({idx}/{total}) Evaluating {ticket['ticket_id']}...", end=" ", flush=True)
        payload = {
            "ticket_id": ticket["ticket_id"],
            "subject": ticket["subject"],
            "body": ticket["body"],
            "customer_email": ticket.get("customer_email"),
            "order_id": ticket.get("order_id"),
        }
        resp = client.post("/triage", json=payload)
        if resp.status_code != 200:
            failures.append((ticket["ticket_id"], [f"HTTP {resp.status_code}: {resp.text}"]))
            print(f"[FAIL] {ticket['ticket_id']} | HTTP {resp.status_code}: {resp.text}", flush=True)
            continue

        actual = resp.json()
        ok, issues = evaluate_ticket_result(ticket, actual)
        status = "PASS" if ok else "FAIL"
        if ok:
            passed += 1
        else:
            failures.append((ticket["ticket_id"], issues))

        tools_str = ",".join(actual.get("tools_called", [])) or "none"
        sources_str = ",".join(actual.get("policy_sources", [])) or "none"
        guardrail_tag = " [GUARDRAIL]" if actual.get("guardrail_triggered") else ""
        print(
            f"[{status}] {ticket['ticket_id']} | cat={actual['category']} "
            f"| esc={actual['escalated']}{guardrail_tag} | tools=[{tools_str}] "
            f"| sources=[{sources_str}] | {actual['latency_ms']}ms",
            flush=True,
        )
        if issues:
            print(f"       -> {', '.join(issues)}", flush=True)

    accuracy = (passed / total * 100.0) if total else 0.0
    print("=" * 72)
    print(f"Summary: {passed}/{total} passed | Overall Accuracy: {accuracy:.1f}%")
    if failures:
        print("Failing cases:")
        for tid, issues in failures:
            print(f"  - {tid}: {', '.join(issues)}")
    return 0 if passed == total else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TicketPilot evaluation suite.")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Run only the first N eval tickets (useful for quick smoke tests).",
    )
    args = parser.parse_args()
    sys.exit(run_evaluation(limit=args.limit))


if __name__ == "__main__":
    main()
