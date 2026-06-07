# tokenwire

Schema-compiled, token-optimized serialization for LLM structured I/O.

## Problem

When LLMs process structured data, the standard format is JSON. But JSON is profoundly wasteful in token space: field names, quotes, braces, brackets, colons, and commas consume 30-50% of the token budget while carrying zero information content for the model. In a typical structured extraction task, you already know the schema, so repeating `"customer_name":` in every record is pure overhead. At scale (thousands of API calls, large context windows stuffed with structured data), this waste translates directly into higher costs and reduced effective context capacity.

## What it does

tokenwire compiles a JSON Schema into a custom, schema-specific wire format that strips all redundant structural tokens. The analogy is protocol buffers: just as protobuf compiles `.proto` files into efficient binary encoding, tokenwire compiles JSON Schema into efficient text encoding optimized for LLM tokenizers.

Given a schema, tokenwire produces:

- A **WireFormat specification** with positional field layout, enum shortcodes, and type-aware encoding rules
- An **encoder** that converts JSON objects into compact wire strings
- A **decoder** that reconstructs JSON objects from wire strings (100% round-trip fidelity)
- **LLM prompt instructions** that tell the model how to read and write the compact format

Encoding rules:
- Field names are eliminated (positional encoding by schema order)
- Quotes around string values are removed
- JSON structural tokens (`{}`, `[]`, `:`, `,`) are replaced with minimal delimiters (`|`, `;`, newline)
- Enum values are replaced with integer indices
- Booleans become `1`/`0`
- Nested objects are flattened into the header line
- Arrays of objects use a count-prefixed line-per-item layout

## Why it is interesting

Most prior work on token-efficient LLM serialization (such as TOON, Token-Oriented Object Notation) proposes a single fixed alternative notation. tokenwire takes a fundamentally different approach: it **compiles** each schema into its own optimized format. This means:

1. **Schema-specific enum codes**: Each enum field gets integer shortcodes (e.g., `"delivered"` becomes `3`), which a fixed format cannot do without schema knowledge.
2. **Type-aware encoding**: The compiler knows which fields are numbers, booleans, or strings, and skips quoting and formatting accordingly.
3. **Structural flattening**: Nested objects and arrays are laid out with the minimum possible delimiter overhead, tuned to the specific nesting depth of each schema.
4. **Tokenizer-aware design**: Delimiters (`|`, `;`, newline) are chosen because they are single tokens in cl100k_base, the dominant LLM tokenizer.

The result: 30-46% token reduction across diverse schema types, with zero information loss.

## Architecture

The system has four modules organized around a compilation pipeline:

[View the architecture diagram on FigJam](https://www.figma.com/board/jpEw1MavI22KrVSDXejYc5)

The diagram shows the flow from JSON Schema input through the compiler to a WireFormat specification, which then drives three runtime paths: encoding (JSON to wire), decoding (wire to JSON), and prompt generation (WireFormat to LLM instructions). A token counter module benchmarks both representations using tiktoken.

```mermaid
graph LR
    A["JSON Schema"] --> B["Schema Parser"]
    B --> C["Format Compiler"]
    C --> D["WireFormat Spec"]
    D --> E["Encoder"]
    D --> F["Decoder"]
    D --> G["Prompt Generator"]
    H["JSON Object"] --> E
    E --> I["Compact Wire String"]
    I --> F
    F --> J["Reconstructed JSON"]
    G --> K["LLM Instructions"]
    I --> M["Token Counter"]
    M --> N["Benchmark Results"]
```

## Results

![Before vs After](docs/before_after.png)

The chart compares average token count per record between standard JSON serialization and tokenwire encoding, measured across 200 samples per schema using the cl100k_base tokenizer (tiktoken). Five diverse schemas were tested, covering flat objects, nested objects, arrays of objects, enum fields, and mixed structures.

| Schema | JSON (avg tokens) | tokenwire (avg tokens) | Reduction |
|---|---|---|---|
| E-commerce Order | 118.2 | 63.4 | 46.4% |
| User Profile | 76.1 | 41.1 | 46.0% |
| API Error | 76.4 | 46.7 | 38.9% |
| Log Entry | 100.6 | 70.5 | 30.0% |
| Product Listing | 126.6 | 75.9 | 40.0% |
| **Overall** | **99,585 total** | **59,506 total** | **40.2%** |

Schemas with more structural overhead (nested objects, arrays, enum fields) show the largest gains. The log entry schema shows the smallest reduction (30%) because its values (trace IDs, timestamps) are inherently long relative to the field names, so structural tokens are a smaller fraction of total tokens. All schemas achieve 100% round-trip fidelity: `decode(encode(obj)) == obj` for every sample.

## How to run

```bash
# Clone and install
git clone https://github.com/joelvarun/tokenwire.git
cd tokenwire
pip install -r requirements.txt

# Run the benchmark and generate the comparison chart
python demo.py
```

The demo will:
1. Compile five JSON schemas into wire formats
2. Generate 200 random sample records per schema
3. Encode each record in both JSON and tokenwire
4. Validate round-trip correctness for every record
5. Count tokens using tiktoken (cl100k_base)
6. Print per-schema statistics
7. Save a comparison chart to `docs/before_after.png`

### Using tokenwire in your own code

```python
import json
from tokenwire import compile_schema, encode, decode, generate_prompt_instructions

# Define your schema
schema = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "age": {"type": "integer"},
        "role": {"type": "string", "enum": ["admin", "editor", "viewer"]},
    },
}

# Compile once
wire = compile_schema(schema, name="user")

# Encode
obj = {"name": "Alice", "age": 30, "role": "editor"}
compact = encode(obj, wire)
print(compact)  # Alice|30|1

# Decode
restored = decode(compact, wire)
assert restored == obj

# Generate LLM prompt instructions
instructions = generate_prompt_instructions(wire, direction="output")
print(instructions)
```

## Example outputs

**E-commerce order (JSON, 118 tokens):**
```json
{"order_id":"ORD-iyn62u8z","customer_name":"Paul White","customer_email":"alice.davis@example.com","order_total":327.3,"currency":"GBP","status":"confirmed","shipping_address":{"street":"987 Birch Dr","city":"Miami","state":"FL","zip_code":"96770","country":"US"},"items":[{"product_name":"Backpack","quantity":3,"unit_price":109.1}]}
```

**Same record in tokenwire (63 tokens):**
```
ORD-iyn62u8z|Paul White|alice.davis@example.com|327.3|2|1|987 Birch Dr|Miami|FL|96770|US|1
Backpack;3;109.1
```

**Generated LLM prompt instructions:**
```
DATA FORMAT: ecommerce_order

This conversation uses a compact data format instead of JSON.
Fields are separated by '|' on one line.
Null = '_', True = '1', False = '0'.

FIELD LAYOUT (positional, no field names):
1. order_id (string)
2. customer_name (string)
3. customer_email (string)
4. order_total (number)
5. currency (enum codes: USD=0, EUR=1, GBP=2, JPY=3, CAD=4)
6. status (enum codes: pending=0, confirmed=1, shipped=2, delivered=3, cancelled=4)
7. shipping_address (nested, flattened into header):
  1. street (string)
  2. city (string)
  3. state (string)
  4. zip_code (string)
  5. country (string)
8. items (count on header line, then one line per item)
   Item sub-fields separated by ';':
    1. product_name (string)
    2. quantity (integer)
    3. unit_price (number)
```

## Limitations

- String values containing the delimiter characters (`|`, `;`, newline) will break encoding. A production version would need escaping or a configurable delimiter set.
- The prompt instructions add a fixed token overhead; the net savings only materialize when processing multiple records against the same schema.
- Currently handles flat objects, nested objects, arrays of objects, arrays of primitives, enums, and booleans. Deeply recursive or union-typed schemas are not yet supported.
