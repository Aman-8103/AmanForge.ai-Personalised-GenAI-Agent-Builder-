"""Tool registry for ForgeAI agents: CSV lookup, safe calculator, open-meteo weather, current date."""

from __future__ import annotations

import ast
import csv
import datetime as dt
import json
import math
import operator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import requests


_BIN_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCS: dict[str, Callable[..., Any]] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": sum,
    "sqrt": math.sqrt,
    "ceil": math.ceil,
    "floor": math.floor,
}


def _eval_ast(node: ast.AST) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_ast(node.left)
        right = _eval_ast(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("Exponent too large")
        return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_ast(node.operand))
    if isinstance(node, ast.List):
        return [_eval_ast(elt) for elt in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(_eval_ast(elt) for elt in node.elts)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn_name = node.func.id
        if fn_name not in _SAFE_FUNCS:
            raise ValueError(f"Unsupported function: {fn_name}")
        args = [_eval_ast(a) for a in node.args]
        return _SAFE_FUNCS[fn_name](*args)
    raise ValueError(f"Disallowed expression node: {type(node).__name__}")


def run_calculator(expression: str) -> dict[str, Any]:
    """Safely evaluate arithmetic and simple math expressions."""
    expr = str(expression).strip()
    if not expr:
        return {"error": "Empty expression"}
    # Strip common currency/comma noise carefully
    cleaned = expr.replace("$", "").replace(",", "")
    try:
        tree = ast.parse(cleaned, mode="eval")
        result = _eval_ast(tree)
        if isinstance(result, float):
            result = round(result, 6)
        return {"expression": expression, "result": result}
    except Exception as exc:
        return {"expression": expression, "error": str(exc)}


def run_current_date(timezone_name: str = "UTC") -> dict[str, Any]:
    """Return the current date and timestamp."""
    now_utc = dt.datetime.now(dt.timezone.utc)
    now_local = dt.datetime.now()
    return {
        "utc_date": now_utc.strftime("%Y-%m-%d"),
        "utc_datetime": now_utc.strftime("%Y-%m-%d %H:%M:%S UTC"),
        "local_date": now_local.strftime("%Y-%m-%d"),
        "day_of_week": now_utc.strftime("%A"),
        "requested_timezone": timezone_name,
    }


def run_open_meteo_weather(location: str, forecast_days: int = 1) -> dict[str, Any]:
    """Query Open-Meteo (keyless public HTTP API) for current & short-term weather."""
    loc = str(location).strip()
    if not loc:
        return {"error": "Location is required"}
    days = max(1, min(int(forecast_days or 1), 7))
    try:
        geo_resp = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": loc, "count": 1, "language": "en", "format": "json"},
            timeout=10,
        )
        geo_resp.raise_for_status()
        geo_data = geo_resp.json()
        results = geo_data.get("results") or []
        if not results:
            return {"error": f"Location not found: {loc}"}
        place = results[0]
        lat, lon = place["latitude"], place["longitude"]

        wx_resp = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,wind_speed_10m,weather_code",
                "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
                "forecast_days": days,
                "timezone": "auto",
            },
            timeout=10,
        )
        wx_resp.raise_for_status()
        wx_data = wx_resp.json()
        return {
            "location": f"{place.get('name')}, {place.get('country', '')}".strip(", "),
            "latitude": lat,
            "longitude": lon,
            "current": wx_data.get("current", {}),
            "daily": wx_data.get("daily", {}),
        }
    except Exception as exc:
        return {"error": f"Weather API request failed: {exc}"}


def run_csv_lookup(
    docs_dir: str,
    filename: str = "",
    query: str = "",
    column_filters: dict[str, str] | str | None = None,
    limit: int = 10,
) -> dict[str, Any]:
    """Search, filter, and inspect rows from CSV files inside docs_dir."""
    root = Path(docs_dir)
    if not root.exists():
        return {"error": f"Docs directory not found: {docs_dir}"}

    if isinstance(column_filters, str):
        try:
            parsed = json.loads(column_filters) if column_filters.strip() else {}
            column_filters = parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            column_filters = {}

    csv_files = sorted(root.rglob("*.csv"))
    if not csv_files:
        return {"error": "No CSV files exist in the document folder."}

    target_files = csv_files
    if filename:
        matched = [p for p in csv_files if p.name.lower() == Path(filename).name.lower()]
        if not matched:
            return {
                "error": f"CSV file '{filename}' not found.",
                "available_csv_files": [p.name for p in csv_files],
            }
        target_files = matched

    max_rows = max(1, min(int(limit or 10), 25))
    query_terms = [t.lower() for t in str(query or "").split() if t.strip()]
    filters = {str(k).lower(): str(v).lower() for k, v in (column_filters or {}).items()}

    all_matches: list[dict[str, Any]] = []
    file_schemas: dict[str, list[str]] = {}
    total_scanned = 0

    for path in target_files:
        with open(path, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            headers = list(reader.fieldnames or [])
            file_schemas[path.name] = headers
            for row_idx, row in enumerate(reader, start=1):
                total_scanned += 1
                row_lower = {k.lower(): str(v or "").lower() for k, v in row.items()}

                # Exact/substring column filters
                filter_ok = True
                for fk, fv in filters.items():
                    if fk not in row_lower or fv not in row_lower[fk]:
                        filter_ok = False
                        break
                if not filter_ok:
                    continue

                # Keyword scoring across all columns
                row_blob = " ".join(row_lower.values())
                if query_terms:
                    hits = sum(1 for term in query_terms if term in row_blob)
                    if hits == 0:
                        continue
                else:
                    hits = 1

                all_matches.append(
                    {
                        "_file": path.name,
                        "_row": row_idx,
                        "_score": hits,
                        **row,
                    }
                )

    all_matches.sort(key=lambda r: (-r["_score"], r["_row"]))
    trimmed = [{k: v for k, v in r.items() if k != "_score"} for r in all_matches[:max_rows]]
    return {
        "files_searched": list(file_schemas.keys()),
        "columns": file_schemas,
        "total_rows_scanned": total_scanned,
        "total_matches": len(all_matches),
        "returned_rows": trimmed,
    }


@dataclass
class ToolSpec:
    name: str
    description: str
    when_to_attach: str
    parameters: dict[str, Any]
    requires_docs_dir: bool = False


TOOL_CATALOG: dict[str, ToolSpec] = {
    "csv_lookup": ToolSpec(
        name="csv_lookup",
        description="Search, filter, and retrieve structured rows from CSV files in the document folder.",
        when_to_attach="Attach ONLY when the document folder contains CSV files and the agent must look up, filter, or compare structured tabular records.",
        parameters={
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Optional CSV filename to target."},
                "query": {"type": "string", "description": "Keywords, part ID, item name, or category to search for."},
                "column_filters": {
                    "type": "object",
                    "description": "Optional mapping of column_name -> substring value filter.",
                    "additionalProperties": {"type": "string"},
                },
                "limit": {"type": "integer", "description": "Max rows to return (default 10, max 25)."},
            },
            "required": [],
        },
        requires_docs_dir=True,
    ),
    "calculator": ToolSpec(
        name="calculator",
        description="Evaluate exact arithmetic and mathematical calculations (totals, discounts, percentages, unit conversions).",
        when_to_attach="Attach ONLY when the brief or documents involve arithmetic calculations, pricing totals, discounts, shipping costs, or quantitative formulas.",
        parameters={
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "Mathematical expression, e.g. '(1250 * 4) * 0.9 + 180'.",
                }
            },
            "required": ["expression"],
        },
    ),
    "open_meteo_weather": ToolSpec(
        name="open_meteo_weather",
        description="Fetch live weather and short-term forecast for a city or port via Open-Meteo HTTP API.",
        when_to_attach="Attach ONLY when the brief explicitly asks for live weather, marine/port weather conditions, or temperature/wind forecasts.",
        parameters={
            "type": "object",
            "properties": {
                "location": {"type": "string", "description": "City or port name, e.g. 'Singapore' or 'Rotterdam'."},
                "forecast_days": {"type": "integer", "description": "Forecast days 1-7 (default 1)."},
            },
            "required": ["location"],
        },
    ),
    "current_date": ToolSpec(
        name="current_date",
        description="Get today's UTC/local calendar date and day of week.",
        when_to_attach="Attach ONLY when the brief requires knowing today's date (e.g., SLA deadlines, contract validity, lead-time arrival dates, or date-sensitive policies).",
        parameters={
            "type": "object",
            "properties": {
                "timezone_name": {"type": "string", "description": "Optional timezone label, default 'UTC'."}
            },
            "required": [],
        },
    ),
}


class ToolRegistry:
    """Manages available tools, schema generation, strict validation, and execution."""

    def __init__(self, docs_dir: str) -> None:
        self.docs_dir = docs_dir

    @staticmethod
    def list_specs() -> list[ToolSpec]:
        return list(TOOL_CATALOG.values())

    @staticmethod
    def describe_for_prompt() -> str:
        lines = []
        for spec in TOOL_CATALOG.values():
            lines.append(
                f"- {spec.name}: {spec.description} | Attachment rule: {spec.when_to_attach}"
            )
        return "\n".join(lines)

    def get_openai_schemas(self, allowed_tools: list[str]) -> list[dict[str, Any]]:
        schemas = []
        for name in allowed_tools:
            spec = TOOL_CATALOG.get(name)
            if not spec:
                continue
            schemas.append(
                {
                    "type": "function",
                    "function": {
                        "name": spec.name,
                        "description": spec.description,
                        "parameters": spec.parameters,
                    },
                }
            )
        return schemas

    def validate_selection(
        self,
        candidate_tools: list[str],
        has_csv_docs: bool,
        brief: str,
        must_answer_topics: list[str] | None = None,
    ) -> tuple[list[str], list[str]]:
        """Enforce strict tool hygiene: drop unknown or clearly unjustified tools."""
        brief_lower = (brief + " " + " ".join(must_answer_topics or [])).lower()
        accepted: list[str] = []
        rejected_notes: list[str] = []

        weather_keywords = ("weather", "forecast", "temperature", "wind", "rain", "storm", "climate", "meteo", "sea state")
        calc_keywords = ("calculat", "total", "cost", "price", "discount", "fee", "sum", "budget", "quote", "math", "margin", "tax", "quantity")
        date_keywords = ("today", "current date", "deadline", "delivery date", "lead time", "expir", "valid", "schedule", "eta", "sla")

        for name in candidate_tools:
            if name not in TOOL_CATALOG:
                rejected_notes.append(f"Dropped unknown tool '{name}'.")
                continue
            if name == "csv_lookup" and not has_csv_docs:
                rejected_notes.append("Dropped 'csv_lookup' because document folder contains no CSV files.")
                continue
            if name == "open_meteo_weather" and not any(kw in brief_lower for kw in weather_keywords):
                rejected_notes.append("Dropped 'open_meteo_weather' because brief/topics do not request weather data.")
                continue
            if name == "calculator" and not (has_csv_docs or any(kw in brief_lower for kw in calc_keywords)):
                rejected_notes.append("Dropped 'calculator' because brief/topics do not involve calculations.")
                continue
            if name == "current_date" and not any(kw in brief_lower for kw in date_keywords):
                rejected_notes.append("Dropped 'current_date' because brief/topics do not require today's date.")
                continue
            if name not in accepted:
                accepted.append(name)

        return accepted, rejected_notes

    def execute(self, tool_name: str, arguments: dict[str, Any] | str, allowed_tools: list[str]) -> str:
        if tool_name not in allowed_tools:
            return json.dumps({"error": f"Tool '{tool_name}' is not enabled for this agent."})
        if tool_name not in TOOL_CATALOG:
            return json.dumps({"error": f"Unknown tool '{tool_name}'."})

        if isinstance(arguments, str):
            try:
                args = json.loads(arguments) if arguments.strip() else {}
            except json.JSONDecodeError:
                args = {}
        else:
            args = dict(arguments or {})

        if tool_name == "csv_lookup":
            result = run_csv_lookup(
                docs_dir=self.docs_dir,
                filename=args.get("filename", ""),
                query=args.get("query", ""),
                column_filters=args.get("column_filters"),
                limit=args.get("limit", 10),
            )
        elif tool_name == "calculator":
            result = run_calculator(args.get("expression", ""))
        elif tool_name == "open_meteo_weather":
            result = run_open_meteo_weather(
                location=args.get("location", ""),
                forecast_days=args.get("forecast_days", 1),
            )
        elif tool_name == "current_date":
            result = run_current_date(args.get("timezone_name", "UTC"))
        else:
            result = {"error": f"Unhandled tool '{tool_name}'"}

        return json.dumps(result, ensure_ascii=False)
