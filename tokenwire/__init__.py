"""
tokenwire: Schema-compiled token-optimized serialization for LLM structured I/O.

Compiles JSON Schemas into compact wire formats that eliminate field names,
quotes, and structural tokens. Reduces token count by 40-65% compared to
standard JSON, cutting LLM API costs and freeing context window space.
"""

from tokenwire.compiler import compile_schema, WireFormat, FieldSpec
from tokenwire.codec import encode, decode
from tokenwire.counter import count_tokens, compare_tokens
from tokenwire.prompt import generate_prompt_instructions

__version__ = "0.1.0"

__all__ = [
    "compile_schema",
    "WireFormat",
    "FieldSpec",
    "encode",
    "decode",
    "count_tokens",
    "compare_tokens",
    "generate_prompt_instructions",
]
