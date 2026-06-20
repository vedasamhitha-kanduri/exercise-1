#!/usr/bin/env python3
"""
extract.py — Extract structured data from an unstructured document using the
Anthropic Claude API.

Supports input files containing HTML, Markdown, or plain text. The file type
is detected from the input file's extension:
    .html, .htm      -> treated as HTML, converted to Markdown first
    .md, .markdown    -> treated as Markdown, used as-is
    .txt and anything else -> treated as plain text, used as-is

The desired output shape is supplied as a JSON Schema file. Claude is asked
to return data conforming to that schema by wrapping the schema as a tool
definition and forcing tool use (tool_choice), so the response is
constrained to the schema's shape rather than parsed out of free-form text.

Usage:
    python extract.py --input document.html --schema schema.json --output result.json

    # Read schema/input from stdin, write JSON to stdout
    cat document.txt | python extract.py --schema schema.json

Environment:
    ANTHROPIC_API_KEY must be set in the environment (the Anthropic SDK
    picks this up automatically). Never hardcode API keys in source for security reasons 

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Optional

try:
    import anthropic
except ImportError as exc:  # pragma: no cover
    sys.stderr.write(
        "The 'anthropic' package is required. Install it with:\n"
        "    pip install anthropic\n"
    )
    raise

try:
    from markdownify import markdownify as html_to_markdown
except ImportError:  # pragma: no cover
    html_to_markdown = None

try:
    from bs4 import BeautifulSoup
except ImportError:  # pragma: no cover
    BeautifulSoup = None


# --------------------------------------------------------------------------
# File type detection + normalization to Markdown/plain text
# --------------------------------------------------------------------------

HTML_EXTENSIONS = {".html", ".htm", ".xhtml"}
MARKDOWN_EXTENSIONS = {".md", ".markdown", ".mdown", ".mkd"}


def detect_file_type(path: Path) -> str:
    """Detect the document type from the file extension.

    Returns one of: "html", "markdown", "text".
    """
    suffix = path.suffix.lower()
    if suffix in HTML_EXTENSIONS:
        return "html"
    if suffix in MARKDOWN_EXTENSIONS:
        return "markdown"
    # Default: treat anything else (.txt, no extension, etc.) as plain text.
    return "text"


def convert_html_to_markdown(html_content: str) -> str:
    """Convert HTML content to Markdown, preserving as much data as possible.

    Pre-cleans the HTML by removing non-content elements (script, style,
    head metadata, comments) using BeautifulSoup, then converts using
    markdownify with settings tuned to retain structure: headings, lists,
    tables, links, images (as alt text + src), and emphasis. Falls back to
    a simple regex-based tag-stripping approach if the libraries aren't
    available.
    """
    if html_to_markdown is not None and BeautifulSoup is not None:
        soup = BeautifulSoup(html_content, "html.parser")

        # Remove elements that contribute no human-readable content.
        for tag_name in ("script", "style", "head", "noscript", "iframe"):
            for tag in soup.find_all(tag_name):
                tag.decompose()

        # Remove HTML comments.
        from bs4 import Comment
        for comment in soup.find_all(string=lambda s: isinstance(s, Comment)):
            comment.extract()

        cleaned_html = str(soup)

        md = html_to_markdown(
            cleaned_html,
            heading_style="ATX",       # '#' style headings
            bullets="-",               # consistent bullet style
            autolinks=False,           # keep [text](url) form, don't bare-link everything
        )
        # Collapse excessive blank lines that markdownify tends to leave behind,
        # while preserving table/paragraph structure.
        lines = md.splitlines()
        cleaned: list[str] = []
        blank_run = 0
        for line in lines:
            if line.strip() == "":
                blank_run += 1
                if blank_run <= 2:
                    cleaned.append("")
            else:
                blank_run = 0
                cleaned.append(line.rstrip())
        return "\n".join(cleaned).strip() + "\n"

    # Fallback: extremely defensive plain-text strip (best-effort only).
    import re

    text = re.sub(r"<(script|style|head|noscript|iframe)[^>]*>.*?</\1>", "", html_content, flags=re.S | re.I)
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.I)
    text = re.sub(r"</p>", "\n\n", text, flags=re.I)
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip() + "\n"


def load_and_normalize_document(input_path: Path) -> tuple[str, str]:
    """Load the input file and normalize it to text suitable for the model.

    Returns (normalized_text, detected_type).
    """
    raw = input_path.read_text(encoding="utf-8", errors="replace")
    file_type = detect_file_type(input_path)

    if file_type == "html":
        normalized = convert_html_to_markdown(raw)
    else:
        # markdown and plain text both pass through unchanged
        normalized = raw

    return normalized, file_type


# --------------------------------------------------------------------------
# JSON Schema loading / light validation helpers
# --------------------------------------------------------------------------

def load_json_schema(schema_path: Path) -> dict[str, Any]:
    with schema_path.open("r", encoding="utf-8") as f:
        schema = json.load(f)
    if not isinstance(schema, dict):
        raise ValueError("JSON schema file must contain a JSON object at the top level.")
    return schema


def _strip_unsupported_schema_keywords(schema: Any) -> Any:
    """Recursively strip JSON Schema keywords that Anthropic's tool-input
    schema (a constrained subset of JSON Schema) does not support, so the
    user's schema file can be a normal, full JSON Schema document.
    """
    unsupported_keys = {"$schema", "$id", "title", "examples", "default"}

    if isinstance(schema, dict):
        cleaned = {}
        for key, value in schema.items():
            if key in unsupported_keys:
                continue
            cleaned[key] = _strip_unsupported_schema_keywords(value)
        return cleaned
    if isinstance(schema, list):
        return [_strip_unsupported_schema_keywords(item) for item in schema]
    return schema


# --------------------------------------------------------------------------
# Claude-based structured extraction
# --------------------------------------------------------------------------

DEFAULT_MODEL = "claude-sonnet-4-6"

EXTRACTION_TOOL_NAME = "record_extracted_data"

SYSTEM_PROMPT = (
    "You are a meticulous data-extraction assistant. You will be given the "
    "content of a document (originally HTML, Markdown, or plain text) and a "
    "JSON Schema describing the exact structure of the data to extract. "
    "Extract only information that is actually present in the document. "
    "Do not invent, guess, or hallucinate values. If a field's value is not "
    "present in the document and the schema does not require it, omit the "
    "field (or use null if the schema allows null). Preserve original "
    "wording for text fields rather than paraphrasing, unless the schema "
    "implies normalization (e.g. dates, numbers, enums). Call the "
    f"'{EXTRACTION_TOOL_NAME}' tool exactly once with the extracted data."
)


def build_extraction_tool(schema: dict[str, Any]) -> dict[str, Any]:
    """Wrap the user-supplied JSON Schema as an Anthropic tool definition so
    Claude's structured/tool-use output enforces the schema shape.
    """
    cleaned_schema = _strip_unsupported_schema_keywords(schema)
    return {
        "name": EXTRACTION_TOOL_NAME,
        "description": (
            "Record the structured data extracted from the document, "
            "conforming exactly to the required schema."
        ),
        "input_schema": cleaned_schema,
    }


def extract_structured_data(
    client: "anthropic.Anthropic",
    document_text: str,
    schema: dict[str, Any],
    *,
    model: str = DEFAULT_MODEL,
    max_tokens: int = 4096,
    extra_instructions: Optional[str] = None,
) -> dict[str, Any]:
    """Call Claude with the document and schema, returning the extracted
    structured data as a Python dict.
    """
    tool = build_extraction_tool(schema)

    user_content = "Document content:\n\n" + document_text
    if extra_instructions:
        user_content += "\n\nAdditional extraction instructions:\n" + extra_instructions

    response = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=SYSTEM_PROMPT,
        tools=[tool],
        tool_choice={"type": "tool", "name": EXTRACTION_TOOL_NAME},
        messages=[{"role": "user", "content": user_content}],
    )

    for block in response.content:
        if block.type == "tool_use" and block.name == EXTRACTION_TOOL_NAME:
            return block.input

    raise RuntimeError(
        "Claude did not return a tool_use block with the extracted data. "
        f"Raw response content: {response.content!r}"
    )


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract structured JSON data from an unstructured document "
            "(HTML, Markdown, or plain text) using the Anthropic Claude API."
        )
    )
    parser.add_argument(
        "--input", "-i",
        type=Path,
        default=None,
        help="Path to the input document. File extension determines type "
             "(.html/.htm -> HTML, .md/.markdown -> Markdown, else plain text). "
             "If omitted, reads document content from stdin (treated as plain text "
             "unless --input-type is given).",
    )
    parser.add_argument(
        "--input-type",
        choices=["html", "markdown", "text"],
        default=None,
        help="Override automatic file-extension-based type detection.",
    )
    parser.add_argument(
        "--schema", "-s",
        type=Path,
        required=True,
        help="Path to a JSON Schema file describing the desired output structure.",
    )
    parser.add_argument(
        "--output", "-o",
        type=Path,
        default=None,
        help="Path to write the extracted JSON output. If omitted, prints to stdout.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Claude model to use (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=4096,
        help="Maximum tokens for the model's response (default: 4096).",
    )
    parser.add_argument(
        "--instructions",
        default=None,
        help="Optional extra natural-language instructions to guide extraction "
             "(e.g. 'dates should be normalized to ISO 8601').",
    )
    parser.add_argument(
        "--save-normalized",
        type=Path,
        default=None,
        help="Optional path to also save the normalized Markdown/text "
             "(useful for debugging HTML-to-Markdown conversion).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)

    # --- Load + normalize the document -----------------------------------
    if args.input is not None:
        if not args.input.exists():
            sys.stderr.write(f"Error: input file not found: {args.input}\n")
            return 1
        if args.input_type:
            raw = args.input.read_text(encoding="utf-8", errors="replace")
            file_type = args.input_type
            normalized = convert_html_to_markdown(raw) if file_type == "html" else raw
        else:
            normalized, file_type = load_and_normalize_document(args.input)
    else:
        raw = sys.stdin.read()
        file_type = args.input_type or "text"
        normalized = convert_html_to_markdown(raw) if file_type == "html" else raw

    if not normalized.strip():
        sys.stderr.write("Error: input document is empty after loading/normalization.\n")
        return 1

    if args.save_normalized:
        args.save_normalized.write_text(normalized, encoding="utf-8")
        sys.stderr.write(f"Normalized document saved to: {args.save_normalized}\n")

    # --- Load schema --------------------------------------------------------
    if not args.schema.exists():
        sys.stderr.write(f"Error: schema file not found: {args.schema}\n")
        return 1
    try:
        schema = load_json_schema(args.schema)
    except (json.JSONDecodeError, ValueError) as exc:
        sys.stderr.write(f"Error: invalid JSON schema file: {exc}\n")
        return 1

    # --- Check API key early for a clear error message -----------------------
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.stderr.write(
            "Error: ANTHROPIC_API_KEY environment variable is not set.\n"
        )
        return 1

    client = anthropic.Anthropic()

    sys.stderr.write(
        f"Detected input type: {file_type} | model: {args.model} | "
        f"document length: {len(normalized)} chars\n"
    )

    try:
        result = extract_structured_data(
            client,
            normalized,
            schema,
            model=args.model,
            max_tokens=args.max_tokens,
            extra_instructions=args.instructions,
        )
    except anthropic.APIError as exc:
        sys.stderr.write(f"Anthropic API error: {exc}\n")
        return 1
    except RuntimeError as exc:
        sys.stderr.write(f"Extraction error: {exc}\n")
        return 1

    output_json = json.dumps(result, indent=2, ensure_ascii=False)

    if args.output:
        args.output.write_text(output_json + "\n", encoding="utf-8")
        sys.stderr.write(f"Extracted data written to: {args.output}\n")
    else:
        print(output_json)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
