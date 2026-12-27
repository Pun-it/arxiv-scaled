"""Work that needs no model: arithmetic, unit conversion, date math, and table lookup."""

import ast
import math
import operator
import re
from collections.abc import Callable
from datetime import date, timedelta

from arxiv_scaled.agent.text import terms

_BINARY: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_PREFIX = re.compile(r"^\s*(?:what\s+is|calculate|compute|evaluate)\s+|[\s?=.]+$", re.I)
_EXPRESSION = re.compile(r"^[\d\s.+\-*/%()^]+$")

# Factor to the base unit of each dimension.
_UNITS: dict[str, tuple[str, float]] = {
    "mm": ("length", 0.001),
    "cm": ("length", 0.01),
    "m": ("length", 1.0),
    "km": ("length", 1000.0),
    "inch": ("length", 0.0254),
    "feet": ("length", 0.3048),
    "mile": ("length", 1609.344),
    "g": ("mass", 0.001),
    "kg": ("mass", 1.0),
    "lb": ("mass", 0.45359237),
    "ms": ("time", 0.001),
    "second": ("time", 1.0),
    "minute": ("time", 60.0),
    "hour": ("time", 3600.0),
    "day": ("time", 86400.0),
    "byte": ("data", 1.0),
    "kb": ("data", 1e3),
    "mb": ("data", 1e6),
    "gb": ("data", 1e9),
    "tb": ("data", 1e12),
    "kib": ("data", 1024.0),
    "mib": ("data", 1024.0**2),
    "gib": ("data", 1024.0**3),
}
_ALIASES = {
    "meter": "m",
    "metre": "m",
    "kilometer": "km",
    "kilometre": "km",
    "foot": "feet",
    "gram": "g",
    "kilogram": "kg",
    "pound": "lb",
    "millisecond": "ms",
    "sec": "second",
}
_CONVERT = re.compile(
    r"^(?:convert|what\s+is)?\s*(?P<value>-?\d+(?:\.\d+)?)\s*(?P<source>[a-z]+)\s+"
    r"(?:to|in|into)\s+(?P<target>[a-z]+)\s*\??$",
    re.I,
)
_DATE = r"(\d{4}-\d{2}-\d{2})"
_BETWEEN = re.compile(rf"days\s+(?:are\s+)?between\s+{_DATE}\s+and\s+{_DATE}", re.I)
_SHIFT = re.compile(rf"(\d{{1,6}})\s+(day|week)s?\s+(after|before)\s+{_DATE}", re.I)


def _number(value: float) -> str:
    return f"{value:.10g}"


def _evaluate(node: ast.expr) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_evaluate(node.operand)
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        left, right = _evaluate(node.left), _evaluate(node.right)
        # A huge exponent would use all memory or time.
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("The exponent is too large.")
        return _BINARY[type(node.op)](left, right)
    raise ValueError("Only numbers and arithmetic operators are allowed.")


def arithmetic(question: str) -> str | None:
    text = _PREFIX.sub("", question).replace("^", "**")
    if len(text) > 200 or not _EXPRESSION.match(text) or not re.search(r"\d\s*[+\-*/%]", text):
        return None
    try:
        value = _evaluate(ast.parse(text.strip(), mode="eval").body)
        return _number(value) if math.isfinite(value) else None
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError, TypeError, RecursionError):
        return None


def _unit(name: str) -> str:
    name = name.lower()
    for candidate in (name, name.removesuffix("s")):
        candidate = _ALIASES.get(candidate, candidate)
        if candidate in _UNITS:
            return candidate
    return ""


def convert(question: str) -> str | None:
    match = _CONVERT.match(question.strip())
    if match is None:
        return None
    source, target = _unit(match["source"]), _unit(match["target"])
    if not source or not target or _UNITS[source][0] != _UNITS[target][0]:
        return None
    value = float(match["value"]) * _UNITS[source][1] / _UNITS[target][1]
    return f"{_number(value)} {match['target']}"


def date_math(question: str) -> str | None:
    try:
        if match := _BETWEEN.search(question):
            first, second = (date.fromisoformat(text) for text in match.groups())
            return f"{abs((second - first).days)} days"
        if match := _SHIFT.search(question):
            days = int(match[1]) * (7 if match[2].lower() == "week" else 1)
            sign = 1 if match[3].lower() == "after" else -1
            return (date.fromisoformat(match[4]) + sign * timedelta(days=days)).isoformat()
    except (ValueError, OverflowError):
        return None
    return None


def compute(question: str) -> tuple[str, str] | None:
    """Returns (tool name, result) when a tool can answer the whole question."""
    tools = (("arithmetic", arithmetic), ("unit conversion", convert), ("date math", date_math))
    for name, tool in tools:
        if (result := tool(question)) is not None:
            return name, result
    return None


def _cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


# Reads tables with pipe characters. PDF tables without them are not found.
def lookup(question: str, text: str) -> tuple[str, str] | None:
    """Returns (value, quoted row) when the question names one row and one column."""
    rows = [_cells(line) for line in text.splitlines() if line.count("|") >= 2]
    rows = [row for row in rows if not all(set(cell) <= set("-: ") for cell in row)]
    if len(rows) < 2:
        return None
    header, body = rows[0], rows[1:]
    wanted = set(terms(question))

    def named(cell: str) -> bool:
        words = set(terms(cell))
        return bool(words) and words <= wanted

    columns = [i for i, cell in enumerate(header) if i and named(cell)]
    matches = [row for row in body if named(row[0]) and len(row) == len(header)]
    if len(columns) != 1 or len(matches) != 1 or not matches[0][columns[0]]:
        return None
    row = matches[0]
    return row[columns[0]], " | ".join(row)
