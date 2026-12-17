"""Execute a small, validated set of DataFrame operations without generated code."""

import json
import re

import pandas as pd


OPERATIONS = frozenset({
    "sum", "mean", "min", "max", "count", "distinct_count",
    "value_counts", "lookup", "group_sum",
})
PLAN_FIELDS = frozenset({"operation", "column", "filter_column", "filter_value", "group_by"})


class InvalidDataframePlan(ValueError):
    """The model's requested operation is outside the supported contract."""


def parse_plan(raw: str) -> dict:
    """Accept one JSON object and reject prose, code, and unexpected fields."""
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
    try:
        plan = json.loads(text)
    except (TypeError, ValueError) as exc:
        raise InvalidDataframePlan("Expected a JSON operation plan.") from exc
    if not isinstance(plan, dict) or set(plan) - PLAN_FIELDS:
        raise InvalidDataframePlan("Unexpected operation plan fields.")
    if plan.get("operation") not in OPERATIONS:
        raise InvalidDataframePlan("Unsupported table operation.")
    return plan


def _column(df: pd.DataFrame, name: object, required: bool = True) -> str | None:
    if name is None and not required:
        return None
    if not isinstance(name, str) or name not in df.columns:
        raise InvalidDataframePlan("The requested column is not in this file.")
    if list(df.columns).count(name) != 1:
        raise InvalidDataframePlan("Duplicate column names are ambiguous.")
    return name


def _number_series(df: pd.DataFrame, column: str) -> pd.Series:
    values = pd.to_numeric(df[column], errors="coerce")
    if values.notna().sum() == 0:
        raise InvalidDataframePlan("The requested column has no numeric values.")
    return values


def _display(value: object) -> str:
    if pd.isna(value):
        return "missing"
    if isinstance(value, (int, float)) and float(value).is_integer():
        return str(int(value))
    return str(value)[:300]


def execute_plan(df: pd.DataFrame, plan: dict) -> str:
    """Validate every operand against the uploaded table before using pandas."""
    if not isinstance(plan, dict) or set(plan) - PLAN_FIELDS:
        raise InvalidDataframePlan("Unexpected operation plan fields.")
    operation = plan.get("operation")
    if operation not in OPERATIONS:
        raise InvalidDataframePlan("Unsupported table operation.")
    column = _column(df, plan.get("column"), required=operation != "count")
    filter_column = _column(df, plan.get("filter_column"), required=False)
    group_by = _column(df, plan.get("group_by"), required=False)
    if (filter_column is None) != (plan.get("filter_value") is None):
        raise InvalidDataframePlan("A filter needs both a column and a value.")
    if filter_column is not None and not isinstance(plan["filter_value"], (str, int, float, bool)):
        raise InvalidDataframePlan("Invalid filter value.")
    if operation == "group_sum" and group_by is None:
        raise InvalidDataframePlan("A grouped sum needs a grouping column.")
    if operation != "group_sum" and group_by is not None:
        raise InvalidDataframePlan("Grouping is unsupported for this operation.")
    if operation == "lookup" and filter_column is None:
        raise InvalidDataframePlan("A lookup needs a filter.")

    data = df
    if filter_column is not None:
        target = str(plan["filter_value"]).strip().casefold()
        data = data.loc[data[filter_column].astype(str).str.strip().str.casefold() == target]
    if data.empty:
        return "No matching rows were found."
    scope = f" where {filter_column} = {_display(plan['filter_value'])}" if filter_column else ""
    if operation == "count":
        return f"Row count{scope}: **{len(data)}**."
    if operation == "lookup":
        values = data[column].head(20).map(_display).tolist()
        return f"{column}{scope}: " + ", ".join(values) + (" (first 20 matches)" if len(data) > 20 else "")
    if operation == "distinct_count":
        return f"Distinct {column} values{scope}: **{data[column].nunique(dropna=True)}**."
    if operation == "value_counts":
        counts = data[column].astype(str).value_counts().head(20)
        return f"Counts for {column}{scope}:\n" + "\n".join(
            f"- {_display(label)}: {count}" for label, count in counts.items()
        )
    numbers = _number_series(data, column)
    if operation == "group_sum":
        totals = pd.DataFrame({group_by: data[group_by], column: numbers}).groupby(group_by, dropna=False)[column].sum().head(20)
        return f"Sum of {column} by {group_by}{scope}:\n" + "\n".join(
            f"- {_display(label)}: {_display(value)}" for label, value in totals.items()
        )
    values = numbers.dropna()
    result = {
        "sum": values.sum,
        "mean": values.mean,
        "min": values.min,
        "max": values.max,
    }[operation]()
    return f"{operation.capitalize()} of {column}{scope}: **{_display(result)}** ({len(values)} numeric rows)."
