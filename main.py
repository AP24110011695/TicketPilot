"""TicketPilot - Week 1: Your First Tool-Calling LLM Call.

Demonstrates the complete tool-calling loop using the Google Gemini API
(`google-genai` Interactions API):
  1. Send a user question along with tool JSON schemas.
  2. Inspect the raw API response to see the model's requested function call(s).
  3. Execute the matching Python function(s) locally.
  4. Send the tool result(s) back to the model via `previous_interaction_id`.
  5. Print the model's final tool-grounded natural-language answer.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

from dotenv import load_dotenv
from google import genai

from tools import TOOL_DECLARATIONS, TOOL_REGISTRY

DEFAULT_MODEL = "gemini-4-hydrogen"
MAX_TOOL_ROUNDS = 5

DEFAULT_DEMO_QUERIES = [
    ("Known order ID", "What's the status of order A123?"),
    ("Unknown order ID", "What's the status of order Z999?"),
    (
        "Stretch goal (chained tool calls)",
        "Who is priya.sharma@example.com, and what is the shipping status of her most recent order?",
    ),
]


def _serialize_interaction(interaction: Any) -> str:
    """Return a pretty-printed JSON string of the raw API response."""
    if hasattr(interaction, "model_dump_json"):
        return interaction.model_dump_json(indent=2)
    return json.dumps(interaction, indent=2, default=str)


def execute_tool_call(name: str, arguments: dict[str, Any] | None) -> dict[str, Any]:
    """Execute a registered Python tool by name with the model-supplied arguments."""
    func = TOOL_REGISTRY.get(name)
    if func is None:
        return {"error": f"Unknown tool: {name}"}

    kwargs = arguments if isinstance(arguments, dict) else {}
    try:
        return func(**kwargs)
    except TypeError as exc:
        return {"error": f"Invalid arguments for '{name}': {exc}"}


def run_tool_calling_query(
    client: genai.Client,
    user_query: str,
    model: str = DEFAULT_MODEL,
    tools: list[dict[str, Any]] = TOOL_DECLARATIONS,
    show_raw: bool = True,
    max_rounds: int = MAX_TOOL_ROUNDS,
) -> str:
    """Run a user query through the Gemini tool-calling loop and return the final answer."""
    print(f"\nUser query: {user_query}")

    interaction = client.interactions.create(
        model=model,
        input=user_query,
        tools=tools,
    )

    for round_num in range(1, max_rounds + 1):
        steps = getattr(interaction, "steps", None) or []
        function_calls = [
            step for step in steps if getattr(step, "type", None) == "function_call"
        ]

        if not function_calls:
            final_text = getattr(interaction, "output_text", None) or ""
            print("\nFinal Answer:")
            print(final_text)
            return final_text

        if show_raw:
            print(f"\n--- Raw API Response (Round {round_num}: tool call requested) ---")
            print(_serialize_interaction(interaction))

        function_results: list[dict[str, Any]] = []
        for fc in function_calls:
            tool_name = fc.name
            tool_args = dict(fc.arguments) if getattr(fc, "arguments", None) else {}
            print(f"\n[Tool Call] {tool_name}({json.dumps(tool_args)})")

            result = execute_tool_call(tool_name, tool_args)
            print(f"[Tool Result] {json.dumps(result)}")

            function_results.append(
                {
                    "type": "function_result",
                    "name": tool_name,
                    "call_id": fc.id,
                    "result": [{"type": "text", "text": json.dumps(result)}],
                }
            )

        interaction = client.interactions.create(
            model=model,
            input=function_results,
            tools=tools,
            previous_interaction_id=interaction.id,
        )

    raise RuntimeError(
        f"Reached max tool-calling rounds ({max_rounds}) without a final response."
    )


def build_client() -> genai.Client:
    """Load environment variables and initialize the Gemini API client."""
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        print(
            "Error: GEMINI_API_KEY is not configured.\n"
            "1. Get a free key at https://aistudio.google.com/apikey\n"
            "2. Copy .env.example to .env\n"
            "3. Set GEMINI_API_KEY=<your_key> inside .env\n"
            "4. Re-run: python main.py",
            file=sys.stderr,
        )
        sys.exit(1)
    return genai.Client(api_key=api_key)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="TicketPilot Week 1: Gemini tool-calling demo."
    )
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="Run a single custom query instead of the default demo scenarios.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=f"Gemini model to use (defaults to GEMINI_MODEL env var or {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--no-raw",
        action="store_true",
        help="Hide the raw JSON API response before tool execution.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    client = build_client()
    model = args.model or os.getenv("GEMINI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
    show_raw = not args.no_raw

    print(f"TicketPilot Week 1 | Model: {model}")
    print("=" * 60)

    if args.query:
        run_tool_calling_query(client, args.query, model=model, show_raw=show_raw)
        return

    for label, query in DEFAULT_DEMO_QUERIES:
        print(f"\n=== Demo: {label} ===")
        run_tool_calling_query(client, query, model=model, show_raw=show_raw)
        print("-" * 60)


if __name__ == "__main__":
    main()
