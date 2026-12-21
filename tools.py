"""Tool functions and JSON schemas for TicketPilot (Week 1).

Provides sample order and customer data along with tool declarations
formatted for the Google Gemini Interactions API.
"""

from typing import Any, Callable

# Sample hardcoded orders database (6 fake orders)
ORDERS: dict[str, dict[str, Any]] = {
    "A123": {
        "order_id": "A123",
        "customer_email": "priya.sharma@example.com",
        "status": "In Transit",
        "carrier": "BlueDart Express",
        "tracking_number": "BD902837465",
        "estimated_delivery": "2026-12-24",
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
        "items": ["Standing Desk Converter"],
        "total_usd": 159.00,
    },
}

# Sample hardcoded customers database (for the Week 1 stretch goal)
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
]

TOOL_REGISTRY: dict[str, Callable[..., dict[str, Any]]] = {
    "lookup_order_status": lookup_order_status,
    "lookup_customer": lookup_customer,
}
