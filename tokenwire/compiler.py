"""
Schema compiler: transforms JSON Schema into a WireFormat specification.

A WireFormat defines a compact, positional encoding tailored to one specific
schema. Each schema gets its own custom codec with enum shortcodes, type-aware
value encoding, and a fixed field layout.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class FieldSpec:
    """Specification for a single field in the wire format."""

    name: str
    field_type: str  # string, number, integer, boolean, enum, array, object
    enum_values: Optional[list[str]] = None
    enum_map: Optional[dict[str, str]] = None
    reverse_enum_map: Optional[dict[str, str]] = None
    nested_fields: Optional[list[FieldSpec]] = None
    items_type: Optional[str] = None  # for arrays of primitives
    required: bool = True


@dataclass
class WireFormat:
    """Compiled wire format specification for a single JSON Schema."""

    name: str
    fields: list[FieldSpec]
    field_sep: str = "|"
    array_field_sep: str = ";"
    null_token: str = "_"
    true_token: str = "1"
    false_token: str = "0"

    def describe(self) -> str:
        """Human-readable description of the wire format layout."""
        lines = [f"Format: {self.name}"]
        lines.append(f"Fields separated by '{self.field_sep}' on one line.")
        lines.append(f"Null = '{self.null_token}', True = '{self.true_token}', False = '{self.false_token}'")
        lines.append("")
        lines.append("Field layout (positional, no field names):")
        position = 1
        for f in self.fields:
            position = _describe_field(f, lines, position, indent=1, wire=self)
        return "\n".join(lines)


def _describe_field(
    f: FieldSpec, lines: list[str], position: int, indent: int, wire: WireFormat
) -> int:
    pad = "  " * indent
    if f.field_type == "enum":
        codes = ", ".join(f"{v} = {f.enum_map[v]}" for v in f.enum_values)
        lines.append(f"{pad}{position}. {f.name} (enum: {codes})")
        return position + 1
    if f.field_type == "array" and f.nested_fields:
        lines.append(
            f"{pad}{position}. {f.name} (array count, then one line per item)"
        )
        lines.append(
            f"{pad}   Item fields separated by '{wire.array_field_sep}':"
        )
        sub_pos = 1
        for nf in f.nested_fields:
            sub_pos = _describe_field(nf, lines, sub_pos, indent + 2, wire)
        return position + 1
    if f.field_type == "array":
        lines.append(
            f"{pad}{position}. {f.name} (primitive array, values joined by '{wire.array_field_sep}')"
        )
        return position + 1
    if f.field_type == "object" and f.nested_fields:
        lines.append(f"{pad}{position}. {f.name} (nested object, flattened):")
        for nf in f.nested_fields:
            position = _describe_field(nf, lines, position, indent + 1, wire)
        return position
    lines.append(f"{pad}{position}. {f.name} ({f.field_type})")
    return position + 1


def _build_enum_map(values: list[str]) -> tuple[dict[str, str], dict[str, str]]:
    """Build bidirectional short codes for enum values using indices."""
    forward = {v: str(i) for i, v in enumerate(values)}
    reverse = {str(i): v for i, v in enumerate(values)}
    return forward, reverse


def compile_schema(schema: dict[str, Any], name: str = "default") -> WireFormat:
    """Compile a JSON Schema into a WireFormat.

    Args:
        schema: A JSON Schema dict with type "object" at the top level.
        name: Human-readable name for this format.

    Returns:
        A WireFormat instance with compiled field specifications.
    """
    if schema.get("type") != "object":
        raise ValueError("Top-level schema must have type 'object'")

    properties = schema.get("properties", {})
    required_set = set(schema.get("required", []))

    fields = []
    for prop_name, prop_schema in properties.items():
        fs = _compile_field(prop_name, prop_schema, prop_name in required_set)
        fields.append(fs)

    return WireFormat(name=name, fields=fields)


def _compile_field(name: str, schema: dict[str, Any], required: bool = True) -> FieldSpec:
    """Compile one JSON Schema property into a FieldSpec."""
    field_type = schema.get("type", "string")

    # Enum
    if "enum" in schema:
        values = schema["enum"]
        fwd, rev = _build_enum_map(values)
        return FieldSpec(
            name=name,
            field_type="enum",
            enum_values=values,
            enum_map=fwd,
            reverse_enum_map=rev,
            required=required,
        )

    # Array
    if field_type == "array":
        items_schema = schema.get("items", {})
        items_type = items_schema.get("type", "string")
        if items_type == "object":
            nested = []
            for pname, pschema in items_schema.get("properties", {}).items():
                nested.append(_compile_field(pname, pschema))
            return FieldSpec(
                name=name,
                field_type="array",
                nested_fields=nested,
                items_type="object",
                required=required,
            )
        return FieldSpec(
            name=name,
            field_type="array",
            items_type=items_type,
            required=required,
        )

    # Nested object
    if field_type == "object":
        nested = []
        for pname, pschema in schema.get("properties", {}).items():
            nested.append(_compile_field(pname, pschema))
        return FieldSpec(
            name=name,
            field_type="object",
            nested_fields=nested,
            required=required,
        )

    return FieldSpec(name=name, field_type=field_type, required=required)
