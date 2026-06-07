"""
tokenwire demo and benchmark.

Defines five diverse JSON schemas, generates sample data for each,
measures token counts for JSON vs tokenwire encoding, validates
round-trip correctness, and produces a comparison chart.
"""

from __future__ import annotations

import json
import os
import random
import string
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tokenwire import compile_schema, encode, decode, compare_tokens
from tokenwire.counter import batch_compare
from tokenwire.prompt import generate_prompt_instructions

# -----------------------------------------------------------------------
# Schemas
# -----------------------------------------------------------------------

SCHEMAS = {
    "ecommerce_order": {
        "type": "object",
        "properties": {
            "order_id": {"type": "string"},
            "customer_name": {"type": "string"},
            "customer_email": {"type": "string"},
            "order_total": {"type": "number"},
            "currency": {"type": "string", "enum": ["USD", "EUR", "GBP", "JPY", "CAD"]},
            "status": {
                "type": "string",
                "enum": ["pending", "confirmed", "shipped", "delivered", "cancelled"],
            },
            "shipping_address": {
                "type": "object",
                "properties": {
                    "street": {"type": "string"},
                    "city": {"type": "string"},
                    "state": {"type": "string"},
                    "zip_code": {"type": "string"},
                    "country": {"type": "string"},
                },
            },
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "product_name": {"type": "string"},
                        "quantity": {"type": "integer"},
                        "unit_price": {"type": "number"},
                    },
                },
            },
        },
    },
    "user_profile": {
        "type": "object",
        "properties": {
            "user_id": {"type": "string"},
            "display_name": {"type": "string"},
            "email": {"type": "string"},
            "age": {"type": "integer"},
            "is_verified": {"type": "boolean"},
            "account_type": {
                "type": "string",
                "enum": ["free", "basic", "premium", "enterprise"],
            },
            "signup_source": {
                "type": "string",
                "enum": ["organic", "referral", "paid_ad", "social_media", "partner"],
            },
            "preferences": {
                "type": "object",
                "properties": {
                    "theme": {"type": "string", "enum": ["light", "dark", "auto"]},
                    "language": {"type": "string"},
                    "notifications_enabled": {"type": "boolean"},
                    "timezone": {"type": "string"},
                },
            },
            "tags": {
                "type": "array",
                "items": {"type": "string"},
            },
        },
    },
    "api_error": {
        "type": "object",
        "properties": {
            "request_id": {"type": "string"},
            "timestamp": {"type": "string"},
            "status_code": {"type": "integer"},
            "error_type": {
                "type": "string",
                "enum": [
                    "validation_error",
                    "authentication_error",
                    "authorization_error",
                    "not_found",
                    "rate_limit_exceeded",
                    "internal_server_error",
                ],
            },
            "message": {"type": "string"},
            "path": {"type": "string"},
            "method": {"type": "string", "enum": ["GET", "POST", "PUT", "PATCH", "DELETE"]},
            "details": {
                "type": "object",
                "properties": {
                    "field": {"type": "string"},
                    "constraint": {"type": "string"},
                    "received_value": {"type": "string"},
                },
            },
        },
    },
    "log_entry": {
        "type": "object",
        "properties": {
            "timestamp": {"type": "string"},
            "level": {
                "type": "string",
                "enum": ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
            },
            "service_name": {"type": "string"},
            "trace_id": {"type": "string"},
            "span_id": {"type": "string"},
            "message": {"type": "string"},
            "duration_ms": {"type": "number"},
            "success": {"type": "boolean"},
            "metadata": {
                "type": "object",
                "properties": {
                    "host": {"type": "string"},
                    "region": {"type": "string"},
                    "version": {"type": "string"},
                },
            },
        },
    },
    "product_listing": {
        "type": "object",
        "properties": {
            "product_id": {"type": "string"},
            "title": {"type": "string"},
            "description": {"type": "string"},
            "price": {"type": "number"},
            "compare_at_price": {"type": "number"},
            "category": {
                "type": "string",
                "enum": [
                    "electronics",
                    "clothing",
                    "home_garden",
                    "books",
                    "sports",
                    "toys",
                    "automotive",
                ],
            },
            "in_stock": {"type": "boolean"},
            "rating": {"type": "number"},
            "review_count": {"type": "integer"},
            "tags": {"type": "array", "items": {"type": "string"}},
            "variants": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "sku": {"type": "string"},
                        "color": {"type": "string"},
                        "size": {"type": "string"},
                        "stock_qty": {"type": "integer"},
                    },
                },
            },
        },
    },
}

# -----------------------------------------------------------------------
# Data generators
# -----------------------------------------------------------------------

FIRST_NAMES = [
    "Alice", "Bob", "Carol", "Dave", "Eve", "Frank", "Grace", "Hank",
    "Ivy", "Jack", "Kate", "Leo", "Mia", "Nick", "Olivia", "Paul",
    "Quinn", "Rita", "Sam", "Tina", "Uma", "Vic", "Wendy", "Xander",
]
LAST_NAMES = [
    "Smith", "Jones", "Brown", "Davis", "Wilson", "Moore", "Taylor",
    "Anderson", "Thomas", "Jackson", "White", "Harris", "Martin", "Garcia",
]
STREETS = [
    "123 Oak St", "456 Maple Ave", "789 Pine Rd", "321 Elm Blvd",
    "654 Cedar Ln", "987 Birch Dr", "111 Walnut Way", "222 Spruce Ct",
]
CITIES = ["Austin", "Denver", "Portland", "Seattle", "Chicago", "Boston", "Miami"]
STATES = ["TX", "CO", "OR", "WA", "IL", "MA", "FL"]
PRODUCTS = [
    "Wireless Mouse", "USB Cable", "Monitor Stand", "Keyboard",
    "Webcam", "Headphones", "Desk Lamp", "Phone Case", "Charger",
    "Notebook", "Backpack", "Water Bottle",
]
TAG_POOL = [
    "sale", "new", "trending", "limited", "organic", "premium",
    "bestseller", "clearance", "eco", "handmade",
]
SERVICES = ["auth-svc", "api-gateway", "billing", "search", "inventory", "notifications"]
HOSTS = ["prod-us-1", "prod-us-2", "prod-eu-1", "prod-ap-1"]
REGIONS = ["us-east-1", "us-west-2", "eu-west-1", "ap-southeast-1"]
VERSIONS = ["2.4.1", "2.4.2", "2.5.0", "3.0.0-rc1"]
ERROR_MESSAGES = [
    "Field 'email' must be a valid email address",
    "Token expired or invalid",
    "Insufficient permissions for this resource",
    "Resource with the given ID was not found",
    "Rate limit of 100 requests per minute exceeded",
    "Unexpected internal error while processing the request",
]
LOG_MESSAGES = [
    "Request processed successfully",
    "Cache miss for key user_profile_12345",
    "Database query took longer than expected",
    "Connection pool exhausted, waiting for available connection",
    "Retrying failed request, attempt 2 of 3",
    "Health check passed",
    "Received shutdown signal, draining connections",
    "Schema validation failed for incoming payload",
]
COLORS = ["Red", "Blue", "Black", "White", "Green", "Silver"]
SIZES = ["XS", "S", "M", "L", "XL", "XXL"]
DESCRIPTIONS = [
    "High quality product designed for everyday use",
    "Compact and lightweight with durable construction",
    "Professional grade with extended warranty included",
    "Versatile design suitable for home and office",
    "Ergonomic build with premium materials throughout",
]


def _rand_id(prefix: str, length: int = 8) -> str:
    return prefix + "".join(random.choices(string.ascii_lowercase + string.digits, k=length))


def _rand_ts() -> str:
    h = random.randint(0, 23)
    m = random.randint(0, 59)
    s = random.randint(0, 59)
    return f"2026-06-{random.randint(1, 7):02d}T{h:02d}:{m:02d}:{s:02d}Z"


def generate_ecommerce_order() -> dict:
    n_items = random.randint(1, 4)
    items = []
    total = 0.0
    for _ in range(n_items):
        qty = random.randint(1, 5)
        price = round(random.uniform(5.0, 150.0), 2)
        total += qty * price
        items.append({
            "product_name": random.choice(PRODUCTS),
            "quantity": qty,
            "unit_price": price,
        })
    idx = random.randint(0, len(CITIES) - 1)
    return {
        "order_id": _rand_id("ORD-"),
        "customer_name": f"{random.choice(FIRST_NAMES)} {random.choice(LAST_NAMES)}",
        "customer_email": f"{random.choice(FIRST_NAMES).lower()}.{random.choice(LAST_NAMES).lower()}@example.com",
        "order_total": round(total, 2),
        "currency": random.choice(["USD", "EUR", "GBP", "JPY", "CAD"]),
        "status": random.choice(["pending", "confirmed", "shipped", "delivered", "cancelled"]),
        "shipping_address": {
            "street": random.choice(STREETS),
            "city": CITIES[idx],
            "state": STATES[idx],
            "zip_code": str(random.randint(10000, 99999)),
            "country": "US",
        },
        "items": items,
    }


def generate_user_profile() -> dict:
    first = random.choice(FIRST_NAMES)
    last = random.choice(LAST_NAMES)
    return {
        "user_id": _rand_id("USR-"),
        "display_name": f"{first} {last}",
        "email": f"{first.lower()}.{last.lower()}@example.com",
        "age": random.randint(18, 70),
        "is_verified": random.choice([True, False]),
        "account_type": random.choice(["free", "basic", "premium", "enterprise"]),
        "signup_source": random.choice(["organic", "referral", "paid_ad", "social_media", "partner"]),
        "preferences": {
            "theme": random.choice(["light", "dark", "auto"]),
            "language": random.choice(["en", "es", "fr", "de", "ja"]),
            "notifications_enabled": random.choice([True, False]),
            "timezone": random.choice(["America/New_York", "Europe/London", "Asia/Tokyo", "US/Pacific"]),
        },
        "tags": random.sample(TAG_POOL, k=random.randint(1, 4)),
    }


def generate_api_error() -> dict:
    return {
        "request_id": _rand_id("req-"),
        "timestamp": _rand_ts(),
        "status_code": random.choice([400, 401, 403, 404, 429, 500]),
        "error_type": random.choice([
            "validation_error", "authentication_error", "authorization_error",
            "not_found", "rate_limit_exceeded", "internal_server_error",
        ]),
        "message": random.choice(ERROR_MESSAGES),
        "path": random.choice(["/api/v1/users", "/api/v1/orders", "/api/v1/products", "/api/v1/billing"]),
        "method": random.choice(["GET", "POST", "PUT", "PATCH", "DELETE"]),
        "details": {
            "field": random.choice(["email", "name", "amount", "id"]),
            "constraint": random.choice(["required", "min_length", "max_value", "format"]),
            "received_value": random.choice(["", "abc", "-1", "null"]),
        },
    }


def generate_log_entry() -> dict:
    return {
        "timestamp": _rand_ts(),
        "level": random.choice(["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]),
        "service_name": random.choice(SERVICES),
        "trace_id": _rand_id("tr-", 16),
        "span_id": _rand_id("sp-", 8),
        "message": random.choice(LOG_MESSAGES),
        "duration_ms": round(random.uniform(0.5, 5000.0), 1),
        "success": random.choice([True, False]),
        "metadata": {
            "host": random.choice(HOSTS),
            "region": random.choice(REGIONS),
            "version": random.choice(VERSIONS),
        },
    }


def generate_product_listing() -> dict:
    price = round(random.uniform(9.99, 499.99), 2)
    n_variants = random.randint(1, 4)
    variants = []
    for _ in range(n_variants):
        variants.append({
            "sku": _rand_id("SKU-", 6),
            "color": random.choice(COLORS),
            "size": random.choice(SIZES),
            "stock_qty": random.randint(0, 200),
        })
    return {
        "product_id": _rand_id("PROD-"),
        "title": random.choice(PRODUCTS),
        "description": random.choice(DESCRIPTIONS),
        "price": price,
        "compare_at_price": round(price * random.uniform(1.1, 1.5), 2),
        "category": random.choice([
            "electronics", "clothing", "home_garden", "books",
            "sports", "toys", "automotive",
        ]),
        "in_stock": random.choice([True, False]),
        "rating": round(random.uniform(1.0, 5.0), 1),
        "review_count": random.randint(0, 2000),
        "tags": random.sample(TAG_POOL, k=random.randint(1, 4)),
        "variants": variants,
    }


GENERATORS = {
    "ecommerce_order": generate_ecommerce_order,
    "user_profile": generate_user_profile,
    "api_error": generate_api_error,
    "log_entry": generate_log_entry,
    "product_listing": generate_product_listing,
}


# -----------------------------------------------------------------------
# Main demo
# -----------------------------------------------------------------------

def run_demo(n_samples: int = 200) -> dict:
    """Run the full benchmark and return results per schema."""
    random.seed(42)

    results = {}
    all_json_total = 0
    all_wire_total = 0

    print("=" * 64)
    print("tokenwire benchmark")
    print("=" * 64)
    print()

    for schema_name, schema_def in SCHEMAS.items():
        wire = compile_schema(schema_def, name=schema_name)
        gen = GENERATORS[schema_name]

        samples = [gen() for _ in range(n_samples)]

        # Validate round-trip for every sample
        round_trip_ok = 0
        for obj in samples:
            encoded = encode(obj, wire)
            decoded = decode(encoded, wire)
            if decoded == obj:
                round_trip_ok += 1

        stats = batch_compare(samples, wire)
        stats["round_trip_pct"] = round(round_trip_ok / n_samples * 100, 1)
        results[schema_name] = stats

        print(f"Schema: {schema_name}")
        print(f"  Samples:          {n_samples}")
        print(f"  Avg JSON tokens:  {stats['avg_json_tokens']}")
        print(f"  Avg Wire tokens:  {stats['avg_wire_tokens']}")
        print(f"  Token reduction:  {stats['reduction_pct']}%")
        print(f"  Round-trip OK:    {stats['round_trip_pct']}%")
        print()

        all_json_total += stats["total_json_tokens"]
        all_wire_total += stats["total_wire_tokens"]

    overall_pct = round((1 - all_wire_total / all_json_total) * 100, 1)
    print("-" * 64)
    print(f"Overall token reduction: {overall_pct}%")
    print(f"Total JSON tokens:       {all_json_total}")
    print(f"Total Wire tokens:       {all_wire_total}")
    print(f"Total tokens saved:      {all_json_total - all_wire_total}")
    print()

    # Show example encoding for one schema
    print("=" * 64)
    print("Example: ecommerce_order")
    print("=" * 64)
    wire = compile_schema(SCHEMAS["ecommerce_order"], name="ecommerce_order")
    sample = generate_ecommerce_order()
    json_text = json.dumps(sample, separators=(",", ":"))
    wire_text = encode(sample, wire)

    print()
    print("JSON representation:")
    print(json.dumps(sample, indent=2))
    print()
    print("tokenwire representation:")
    print(wire_text)
    print()
    print("Format specification (for LLM prompt):")
    print(generate_prompt_instructions(wire, direction="output"))

    return results


def generate_chart(results: dict) -> None:
    """Generate the before/after comparison bar chart."""
    schema_labels = {
        "ecommerce_order": "E-commerce\nOrder",
        "user_profile": "User\nProfile",
        "api_error": "API\nError",
        "log_entry": "Log\nEntry",
        "product_listing": "Product\nListing",
    }

    names = list(results.keys())
    labels = [schema_labels.get(n, n) for n in names]
    json_vals = [results[n]["avg_json_tokens"] for n in names]
    wire_vals = [results[n]["avg_wire_tokens"] for n in names]
    reductions = [results[n]["reduction_pct"] for n in names]

    x = np.arange(len(names))
    width = 0.32

    fig, ax = plt.subplots(figsize=(10, 5.5))

    bars_json = ax.bar(x - width / 2, json_vals, width, label="JSON", color="#4C72B0", edgecolor="white", linewidth=0.5)
    bars_wire = ax.bar(x + width / 2, wire_vals, width, label="tokenwire", color="#DD8452", edgecolor="white", linewidth=0.5)

    # Annotate reduction percentages
    for i, (jv, wv, red) in enumerate(zip(json_vals, wire_vals, reductions)):
        ax.annotate(
            f"-{red:.0f}%",
            xy=(x[i] + width / 2, wv),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color="#DD8452",
        )

    ax.set_ylabel("Average tokens per record", fontsize=11)
    ax.set_title("Token count: JSON vs tokenwire (lower is better)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.legend(fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylim(0, max(json_vals) * 1.2)

    fig.tight_layout()

    out_path = Path(__file__).parent / "docs" / "before_after.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)
    print(f"Chart saved to {out_path}")


if __name__ == "__main__":
    results = run_demo(n_samples=200)
    generate_chart(results)
