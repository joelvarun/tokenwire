"""
Token counting utilities using tiktoken.

Compares token counts between JSON and tokenwire representations
for the same data, across multiple tokenizer models.
"""

from __future__ import annotations
import json
from dataclasses import dataclass
from typing import Any

import tiktoken

from tokenwire.compiler import WireFormat
from tokenwire.codec import encode


@dataclass
class TokenComparison:
    """Result of comparing JSON vs tokenwire token counts."""

    json_tokens: int
    wire_tokens: int
    savings: int
    reduction_pct: float
    json_text: str
    wire_text: str


def count_tokens(text: str, encoding_name: str = "cl100k_base") -> int:
    """Count the number of tokens in a string using the specified encoding."""
    enc = tiktoken.get_encoding(encoding_name)
    return len(enc.encode(text))


def compare_tokens(
    obj: dict[str, Any],
    wire: WireFormat,
    encoding_name: str = "cl100k_base",
) -> TokenComparison:
    """Compare token counts between JSON and tokenwire for a single object."""
    json_text = json.dumps(obj, separators=(",", ":"))
    wire_text = encode(obj, wire)

    json_tok = count_tokens(json_text, encoding_name)
    wire_tok = count_tokens(wire_text, encoding_name)
    savings = json_tok - wire_tok
    pct = (savings / json_tok * 100) if json_tok > 0 else 0.0

    return TokenComparison(
        json_tokens=json_tok,
        wire_tokens=wire_tok,
        savings=savings,
        reduction_pct=pct,
        json_text=json_text,
        wire_text=wire_text,
    )


def batch_compare(
    objects: list[dict[str, Any]],
    wire: WireFormat,
    encoding_name: str = "cl100k_base",
) -> dict[str, float]:
    """Compare token counts over a batch, returning aggregate stats."""
    total_json = 0
    total_wire = 0

    for obj in objects:
        cmp = compare_tokens(obj, wire, encoding_name)
        total_json += cmp.json_tokens
        total_wire += cmp.wire_tokens

    savings = total_json - total_wire
    pct = (savings / total_json * 100) if total_json > 0 else 0.0

    return {
        "count": len(objects),
        "total_json_tokens": total_json,
        "total_wire_tokens": total_wire,
        "total_savings": savings,
        "reduction_pct": round(pct, 1),
        "avg_json_tokens": round(total_json / len(objects), 1) if objects else 0,
        "avg_wire_tokens": round(total_wire / len(objects), 1) if objects else 0,
    }
