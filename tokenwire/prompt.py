"""
LLM prompt instruction generator.

Given a compiled WireFormat, produces the system prompt text that tells
an LLM how to consume and produce data in the compact format.
"""

from __future__ import annotations

from tokenwire.compiler import WireFormat, FieldSpec


def generate_prompt_instructions(wire: WireFormat, direction: str = "both") -> str:
    """Generate LLM-facing instructions for the wire format.

    Args:
        wire: Compiled WireFormat specification.
        direction: "input" (LLM reads wire), "output" (LLM writes wire),
                   or "both".

    Returns:
        Instruction text to include in the system or user prompt.
    """
    parts: list[str] = []

    parts.append(f"DATA FORMAT: {wire.name}")
    parts.append("")
    parts.append("This conversation uses a compact data format instead of JSON.")
    parts.append(f"Fields are separated by '{wire.field_sep}' on one line.")
    parts.append(f"Null = '{wire.null_token}', True = '{wire.true_token}', False = '{wire.false_token}'.")
    parts.append("")

    parts.append("FIELD LAYOUT (positional, no field names):")
    _render_field_layout(wire.fields, parts, wire, indent=0)
    parts.append("")

    if direction in ("input", "both"):
        parts.append("READING DATA: Each record follows this layout exactly.")
        parts.append("Parse fields by position. Do not expect JSON keys.")
        parts.append("")

    if direction in ("output", "both"):
        parts.append("WRITING DATA: Output records in this layout exactly.")
        parts.append("Do not wrap in JSON. Do not include field names.")
        parts.append(f"Separate fields with '{wire.field_sep}'. One record per block.")
        parts.append("")

    return "\n".join(parts)


def _render_field_layout(
    fields: list[FieldSpec],
    lines: list[str],
    wire: WireFormat,
    indent: int,
) -> None:
    pad = "  " * indent
    for i, f in enumerate(fields):
        pos = i + 1
        if f.field_type == "enum" and f.enum_map:
            codes = ", ".join(f"{v}={f.enum_map[v]}" for v in (f.enum_values or []))
            lines.append(f"{pad}{pos}. {f.name} (enum codes: {codes})")
        elif f.field_type == "array" and f.nested_fields:
            lines.append(f"{pad}{pos}. {f.name} (count on header line, then one line per item)")
            lines.append(f"{pad}   Item sub-fields separated by '{wire.array_field_sep}':")
            _render_field_layout(f.nested_fields, lines, wire, indent + 2)
        elif f.field_type == "array":
            lines.append(f"{pad}{pos}. {f.name} (values joined by '{wire.array_field_sep}')")
        elif f.field_type == "object" and f.nested_fields:
            lines.append(f"{pad}{pos}. {f.name} (nested, flattened into header):")
            _render_field_layout(f.nested_fields, lines, wire, indent + 1)
        else:
            lines.append(f"{pad}{pos}. {f.name} ({f.field_type})")
