"""Tool functions and JSON schemas for TicketPilot (Weeks 1 & 2).

Provides order/customer lookup, keyword-based ticket classification,
refund eligibility checks, and human escalation tools formatted for
the Google Gemini Interactions API.
"""

from __future__ import annotations

from typing import Any, Callable

import rag

# Sample hardcoded orders database (6 fake orders)
ORDERS: dict[str, dict[str, Any]] = {
    "A123": {
        "order_id": "A123",
        "customer_email": "priya.sharma@example.com",
        "status": "In Transit",
        "carrier": "BlueDart Express",
        "tracking_number": "BD902837465",
        "estimated_delivery": "2026-12-24",
        "days_since_delivery": None,
        "items": ["Wireless Mechanical Keyboard"],
        "total_usd": 89.99,
    },
    "A124": {
        "order_id": "A124",
        "customer_email": "arjun.mehta@example.com",
        "status": "Delivered",
        "carrier": "FedEx Ground",
        "tracking_number": "FX445198203",
        "delivered_on": "2026-12-19",
        "days_since_delivery": 8,
        "items": ["USB-C Docking Station", "HDMI Cable (2m)"],
        "total_usd": 124.50,
    },
    "B205": {
        "order_id": "B205",
        "customer_email": "maya.nair@example.com",
        "status": "Processing",
        "carrier": None,
        "tracking_number": None,
        "estimated_delivery": "2026-12-28",
        "days_since_delivery": None,
        "items": ["Noise-Cancelling Headphones"],
        "total_usd": 199.00,
    },
    "B206": {
        "order_id": "B206",
        "customer_email": "priya.sharma@example.com",
        "status": "Delivered",
        "carrier": "DHL Express",
        "tracking_number": "DHL771203948",
        "delivered_on": "2026-12-10",
        "days_since_delivery": 17,
        "items": ["Ergonomic Mouse Pad"],
        "total_usd": 24.00,
    },
    "C310": {
        "order_id": "C310",
        "customer_email": "rohan.verma@example.com",
        "status": "Cancelled",
        "carrier": None,
        "tracking_number": None,
        "cancellation_reason": "Cancelled by customer before shipment",
        "days_since_delivery": None,
        "items": ["27-inch 4K Monitor"],
        "total_usd": 349.00,
    },
    "D415": {
        "order_id": "D415",
        "customer_email": "ananya.rao@example.com",
        "status": "Delayed",
        "carrier": "UPS Standard",
        "tracking_number": "1Z999AA10123456784",
        "estimated_delivery": "2026-12-27",
        "delay_reason": "Weather disruption at regional hub",
        "days_since_delivery": None,
        "items": ["Standing Desk Converter"],
        "total_usd": 159.00,
    },
}

# Sample hardcoded customers database
CUSTOMERS: dict[str, dict[str, Any]] = {
    "priya.sharma@example.com": {
        "name": "Priya Sharma",
        "email": "priya.sharma@example.com",
        "tier": "Pro",
        "recent_order_ids": ["A123", "B206"],
    },
    "arjun.mehta@example.com": {
        "name": "Arjun Mehta",
        "email": "arjun.mehta@example.com",
        "tier": "Standard",
        "recent_order_ids": ["A124"],
    },
    "maya.nair@example.com": {
        "name": "Maya Nair",
        "email": "maya.nair@example.com",
        "tier": "Pro",
        "recent_order_ids": ["B205"],
    },
    "rohan.verma@example.com": {
        "name": "Rohan Verma",
        "email": "rohan.verma@example.com",
        "tier": "Standard",
        "recent_order_ids": ["C310"],
    },
    "ananya.rao@example.com": {
        "name": "Ananya Rao",
        "email": "ananya.rao@example.com",
        "tier": "Standard",
        "recent_order_ids": ["D415"],
    },
}

CATEGORY_KEYWORDS: dict[str, list[str]] = {
    "billing": [
        "refund",
        "charge",
        "charged",
        "invoice",
        "receipt",
        "payment",
        "billing",
        "chargeback",
        "unauthorized",
        "reimbursement",
        "tax",
        "pricing",
        "warranty",
        "replacement",
        "dead on arrival",
    ],
    "shipping": [
        "shipping",
        "shipped",
        "delivery",
        "delivered",
        "tracking",
        "track",
        "transit",
        "delayed",
        "carrier",
        "package",
        "where is my",
        "order status",
    ],
    "bug": [
        "bug",
        "crash",
        "crashes",
        "error",
        "500",
        "freeze",
        "freezes",
        "not responding",
        "broken",
        "login",
        "glitch",
    ],
}


def lookup_order_status(order_id: str) -> dict[str, Any]:
    """Look up the current shipping status of an order by its ID."""
    normalized_id = order_id.strip().upper()
    order = ORDERS.get(normalized_id)
    if order is None:
        return {
            "found": False,
            "order_id": normalized_id,
            "message": f"Order '{normalized_id}' was not found.",
        }
    return {"found": True, **order}


def lookup_customer(email: str) -> dict[str, Any]:
    """Look up a customer profile and their recent order IDs by email address."""
    normalized_email = email.strip().lower()
    customer = CUSTOMERS.get(normalized_email)
    if customer is None:
        return {
            "found": False,
            "email": normalized_email,
            "message": f"Customer '{normalized_email}' was not found.",
        }
    return {"found": True, **customer}


def classify_ticket_category(text: str) -> dict[str, Any]:
    """Classify a support ticket into billing, shipping, bug, or other using keywords."""
    lowered = text.lower()
    scores: dict[str, int] = {
        category: sum(1 for kw in keywords if kw in lowered)
        for category, keywords in CATEGORY_KEYWORDS.items()
    }
    best_category = max(scores, key=lambda c: scores[c])
    best_score = scores[best_category]

    if best_score == 0:
        return {
            "category": "other",
            "matched_keywords": [],
            "scores": scores,
        }

    matched = [kw for kw in CATEGORY_KEYWORDS[best_category] if kw in lowered]
    return {
        "category": best_category,
        "matched_keywords": matched,
        "scores": scores,
    }


def check_refund_eligibility(order_id: str) -> dict[str, Any]:
    """Check whether a given order is eligible for a refund based on its status."""
    normalized_id = order_id.strip().upper()
    order = ORDERS.get(normalized_id)
    if order is None:
        return {
            "found": False,
            "order_id": normalized_id,
            "eligible": False,
            "reason": f"Order '{normalized_id}' was not found, so refund eligibility cannot be confirmed.",
        }

    status = order["status"]
    total = order["total_usd"]
    days_since_delivery = order.get("days_since_delivery")

    if status == "Processing":
        return {
            "found": True,
            "order_id": normalized_id,
            "status": status,
            "eligible": True,
            "refund_type": "full_cancellation",
            "amount_usd": total,
            "reason": "Order has not shipped yet and qualifies for a full cancellation refund.",
        }
    if status == "Delayed":
        return {
            "found": True,
            "order_id": normalized_id,
            "status": status,
            "eligible": True,
            "refund_type": "full_or_reroute",
            "amount_usd": total,
            "reason": "Shipment is delayed by a carrier disruption; eligible for a full refund or free replacement.",
        }
    if status == "Delivered":
        if days_since_delivery is not None and days_since_delivery <= 30:
            return {
                "found": True,
                "order_id": normalized_id,
                "status": status,
                "eligible": True,
                "refund_type": "return_for_refund",
                "amount_usd": total,
                "reason": (
                    f"Delivered {days_since_delivery} days ago, which is within the 30-day return window."
                ),
            }
        return {
            "found": True,
            "order_id": normalized_id,
            "status": status,
            "eligible": False,
            "refund_type": "none",
            "amount_usd": 0.0,
            "reason": "Order is outside the 30-day return window.",
        }
    if status == "In Transit":
        return {
            "found": True,
            "order_id": normalized_id,
            "status": status,
            "eligible": False,
            "refund_type": "wait_for_delivery",
            "amount_usd": 0.0,
            "reason": "Order is currently in transit. Customer can request a return once it is delivered.",
        }
    if status == "Cancelled":
        return {
            "found": True,
            "order_id": normalized_id,
            "status": status,
            "eligible": False,
            "refund_type": "already_cancelled",
            "amount_usd": 0.0,
            "reason": "Order is already cancelled. Any pending charge should drop off in 3-5 business days.",
        }

    return {
        "found": True,
        "order_id": normalized_id,
        "status": status,
        "eligible": False,
        "reason": f"Manual review required for order status '{status}'.",
    }


def escalate_to_human(reason: str) -> dict[str, Any]:
    """Escalate a ticket to a human support specialist with a clear reason."""
    clean_reason = reason.strip() or "Low confidence or requires manual review."
    return {
        "escalated": True,
        "queue": "human_support_tier_2",
        "reason": clean_reason,
    }


def search_policy_docs(query: str, top_k: int = 3) -> dict[str, Any]:
    """Search company policy documents for rules relevant to the query."""
    return rag.search_policy_docs(query=query, top_k=top_k)


# Tool schemas in the Google Gemini Interactions API format
TOOL_DECLARATIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "name": "lookup_order_status",
        "description": (
            "Look up the current shipping status, carrier, tracking number, "
            "and estimated delivery date of a support order by its order ID."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "string",
                    "description": "The unique order identifier, for example 'A123'.",
                }
            },
            "required": ["order_id"],
        },
    },
    {
        "type": "function",
        "name": "lookup_customer",
        "description": (
            "Look up a customer's name, membership tier, and list of recent "
            "order IDs using their email address."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "email": {
                    "type": "string",
                    "description": "The customer's email address, for example 'priya.sharma@example.com'.",
                }
            },
            "required": ["email"],
        },
    },
    {
        "type": "function",
        "name": "classify_ticket_category",
        "description": (
            "Classify a support ticket into exactly one category (billing, shipping, "
            "bug, or other) using keyword rules. Always call this for every ticket."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "The combined subject and body text of the support ticket.",
                }
            },
            "required": ["text"],
        },
    },
    {
        "type": "function",
        "name": "check_refund_eligibility",
        "description": (
            "Check whether an order qualifies for a refund, cancellation, or return "
            "given its order ID. Always call this before answering any refund question "
            "that references an order ID."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "string",
                    "description": "The unique order identifier, for example 'D415'.",
                }
            },
            "required": ["order_id"],
        },
    },
    {
        "type": "function",
        "name": "escalate_to_human",
        "description": (
            "Escalate a ticket to a human support specialist when the issue involves "
            "legal threats, fraud/unauthorized charges, chargebacks, enterprise contract "
            "negotiations, or when you cannot resolve the ticket confidently with tools."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "reason": {
                    "type": "string",
                    "description": "Short explanation of why a human agent needs to review this ticket.",
                }
            },
            "required": ["reason"],
        },
    },
    {
        "type": "function",
        "name": "search_policy_docs",
        "description": (
            "Search the internal company policy knowledge base (refund, shipping, "
            "escalation, warranty, and billing policies) using semantic retrieval. "
            "Always call this before drafting any reply that mentions a refund rule, "
            "deadline, return window, shipping timeline, warranty, invoice, or policy."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural-language policy question or topic to search for.",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Number of policy chunks to return (default 3, max 5).",
                },
            },
            "required": ["query"],
        },
    },
]

TOOL_REGISTRY: dict[str, Callable[..., dict[str, Any]]] = {
    "lookup_order_status": lookup_order_status,
    "lookup_customer": lookup_customer,
    "classify_ticket_category": classify_ticket_category,
    "check_refund_eligibility": check_refund_eligibility,
    "escalate_to_human": escalate_to_human,
    "search_policy_docs": search_policy_docs,
}
