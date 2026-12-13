"""Describe the *shape* of one raw model output, without judging values.

Used by the consistency demo and by `compare --runs`: two runs have the
same shape when they use the same keys and the same JSON types.
"""

import json
from dataclasses import dataclass

from models.invoice import Invoice

SCHEMA_KEYS = frozenset(Invoice.model_fields)
MONEY_KEYS = ("subtotal", "total", "unit_price", "amount")


@dataclass(frozen=True)
class Shape:
    """What one raw output looks like."""

    parsed: bool
    wrapper: str              # "clean", "fenced" or "prose"
    missing: tuple[str, ...]  # schema keys not in the output
    extra: tuple[str, ...]    # output keys not in the schema
    money_types: str          # e.g. "number" or "number+string"
    paths: frozenset[str]     # every key path with its JSON type

    @property
    def matches_schema(self) -> bool:
        """Top-level keys are exactly the schema keys."""
        return self.parsed and not self.missing and not self.extra


def shape_of(raw: str) -> Shape:
    """Parse the outermost {...} of a raw output and describe it."""
    start, end = raw.find("{"), raw.rfind("}")
    try:
        data = json.loads(raw[start:end + 1]) if start != -1 else None
    except json.JSONDecodeError:
        data = None
    if not isinstance(data, dict):
        return Shape(False, wrapper_of(raw), (), (), "-", frozenset())
    keys = set(data)
    return Shape(
        parsed=True,
        wrapper=wrapper_of(raw),
        missing=tuple(sorted(SCHEMA_KEYS - keys)),
        extra=tuple(sorted(keys - SCHEMA_KEYS)),
        money_types="+".join(sorted(money_types(data))) or "-",
        paths=frozenset(type_paths(data)),
    )


def wrapper_of(raw: str) -> str:
    """Is there text around the JSON (fences or a sentence)?"""
    text = raw.strip()
    if text.startswith("```"):
        return "fenced"
    if text.startswith("{") and text.endswith("}"):
        return "clean"
    return "prose"


def json_type(value) -> str:
    """JSON type name of a Python value from json.loads."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int | float):
        return "number"
    if isinstance(value, str):
        return "string"
    return "array" if isinstance(value, list) else "object"


def type_paths(value, path: str = "") -> set[str]:
    """Key paths with their type, e.g. 'line_items[].amount:number'."""
    if isinstance(value, dict):
        paths = set()
        for key, item in value.items():
            paths |= type_paths(item, f"{path}.{key}" if path else key)
        return paths
    if isinstance(value, list):
        paths = {f"{path}:array"}
        for item in value:
            paths |= type_paths(item, f"{path}[]")
        return paths
    if value is None:  # null is allowed for many fields: not a new shape
        return set()
    return {f"{path}:{json_type(value)}"}


def money_types(data: dict) -> set[str]:
    """JSON types used by the money fields (null is not counted)."""
    found = set()
    for path in type_paths(data):
        key, kind = path.rsplit(":", 1)
        if key.split(".")[-1] in MONEY_KEYS:
            found.add(kind)
    return found
