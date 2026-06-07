"""
Encoder and decoder for tokenwire format.

Encoding rules:
  - All non-array-of-objects values go into the header line, separated by '|'.
  - Enum values are replaced with integer indices.
  - Booleans become '1' / '0'.
  - Nulls become '_'.
  - Nested objects are flattened into the header.
  - Arrays of primitives are joined by ';' within a single header slot.
  - Arrays of objects: the header slot holds the item count. Each item
    occupies one subsequent line, with sub-fields separated by ';'.
"""

from __future__ import annotations
from typing import Any

from tokenwire.compiler import FieldSpec, WireFormat


# ---------------------------------------------------------------------------
# Encode
# ---------------------------------------------------------------------------

def encode(obj: dict[str, Any], wire: WireFormat) -> str:
    """Encode a Python dict into a tokenwire string."""
    header_parts: list[str] = []
    body_lines: list[str] = []

    for field in wire.fields:
        value = obj.get(field.name)
        _encode_field(value, field, wire, header_parts, body_lines)

    result = wire.field_sep.join(header_parts)
    if body_lines:
        result += "\n" + "\n".join(body_lines)
    return result


def _encode_field(
    value: Any,
    field: FieldSpec,
    wire: WireFormat,
    header: list[str],
    body: list[str],
) -> None:
    if field.field_type == "array" and field.nested_fields:
        items = value if value else []
        header.append(str(len(items)))
        for item in items:
            parts = []
            for nf in field.nested_fields:
                parts.append(_encode_primitive(item.get(nf.name), nf, wire))
            body.append(wire.array_field_sep.join(parts))
    elif field.field_type == "array":
        items = value if value else []
        encoded = [_encode_primitive(v, FieldSpec(name="", field_type=field.items_type or "string"), wire) for v in items]
        header.append(wire.array_field_sep.join(encoded))
    elif field.field_type == "object" and field.nested_fields:
        sub = value if value else {}
        for nf in field.nested_fields:
            header.append(_encode_primitive(sub.get(nf.name), nf, wire))
    else:
        header.append(_encode_primitive(value, field, wire))


def _encode_primitive(value: Any, field: FieldSpec, wire: WireFormat) -> str:
    if value is None:
        return wire.null_token
    if field.field_type == "boolean":
        return wire.true_token if value else wire.false_token
    if field.field_type == "enum" and field.enum_map:
        return field.enum_map.get(str(value), str(value))
    return str(value)


# ---------------------------------------------------------------------------
# Decode
# ---------------------------------------------------------------------------

def decode(wire_string: str, wire: WireFormat) -> dict[str, Any]:
    """Decode a tokenwire string back into a Python dict."""
    lines = wire_string.strip().split("\n")
    header_tokens = lines[0].split(wire.field_sep)

    result: dict[str, Any] = {}
    h_idx = 0
    l_idx = 1  # line cursor for body

    for field in wire.fields:
        if field.field_type == "array" and field.nested_fields:
            count = int(header_tokens[h_idx])
            h_idx += 1
            items = []
            for _ in range(count):
                if l_idx >= len(lines):
                    break
                parts = lines[l_idx].split(wire.array_field_sep)
                l_idx += 1
                item: dict[str, Any] = {}
                for j, nf in enumerate(field.nested_fields):
                    if j < len(parts):
                        item[nf.name] = _decode_primitive(parts[j], nf, wire)
                items.append(item)
            result[field.name] = items

        elif field.field_type == "array":
            raw = header_tokens[h_idx] if h_idx < len(header_tokens) else ""
            h_idx += 1
            if raw:
                prim_field = FieldSpec(name="", field_type=field.items_type or "string")
                result[field.name] = [
                    _decode_primitive(v, prim_field, wire)
                    for v in raw.split(wire.array_field_sep)
                ]
            else:
                result[field.name] = []

        elif field.field_type == "object" and field.nested_fields:
            sub: dict[str, Any] = {}
            for nf in field.nested_fields:
                if h_idx < len(header_tokens):
                    sub[nf.name] = _decode_primitive(header_tokens[h_idx], nf, wire)
                    h_idx += 1
            result[field.name] = sub

        else:
            if h_idx < len(header_tokens):
                result[field.name] = _decode_primitive(header_tokens[h_idx], field, wire)
                h_idx += 1

    return result


def _decode_primitive(token: str, field: FieldSpec, wire: WireFormat) -> Any:
    if token == wire.null_token:
        return None
    if field.field_type == "boolean":
        return token == wire.true_token
    if field.field_type == "integer":
        try:
            return int(token)
        except ValueError:
            return 0
    if field.field_type == "number":
        try:
            return float(token)
        except ValueError:
            return 0.0
    if field.field_type == "enum" and field.reverse_enum_map:
        return field.reverse_enum_map.get(token, token)
    return token
