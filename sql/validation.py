"""Deterministic SQL safety gate and result sanity checks."""
import re

import config

WHITELISTED_TABLES = {
    "reservations", "property", "events",
    "event_bookings", "budget_targets", "competitor_rates",
}
PROPERTY_SCOPED_TABLES = {"reservations", "event_bookings", "budget_targets"}
WRITE_KEYWORDS = [
    "INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "TRUNCATE",
    "CREATE", "GRANT", "REVOKE", "EXEC", "EXECUTE",
]

# ── SQL Safety Gate ───────────────────────────────────────────────────────────


def _count_statements(sql: str) -> int:
    in_string = False
    i = 0
    extra = 0
    while i < len(sql):
        ch = sql[i]
        if in_string:
            if ch == "'":
                if i + 1 < len(sql) and sql[i + 1] == "'":
                    i += 2
                    continue
                in_string = False
        else:
            if ch == "'":
                in_string = True
            elif ch == ";" and sql[i + 1:].strip():
                extra += 1
        i += 1
    return 1 + extra


def _extract_cte_names(sql: str) -> set[str]:
    return {m.group(1).lower() for m in re.finditer(r'\b(\w+)\s+AS\s*\(', sql, re.IGNORECASE)}


def _extract_table_refs(sql: str) -> set[str]:
    return {
        m.group(1).lower()
        for m in re.finditer(r'\b(?:FROM|JOIN)\s+(?:\w+\.)?(\w+)', sql, re.IGNORECASE)
    }


def validate_sql_safety(sql: str) -> tuple[bool, list[str]]:
    errors: list[str] = []
    property_id = config.PROPERTY_ID

    for kw in WRITE_KEYWORDS:
        if re.search(rf'\b{kw}\b', sql, re.IGNORECASE):
            errors.append(f"WRITE_OP: forbidden keyword '{kw}' detected")

    if _count_statements(sql) > 1:
        errors.append("MULTI_STATEMENT: more than one SQL statement detected")

    cte_names = _extract_cte_names(sql)
    table_refs = _extract_table_refs(sql) - cte_names
    for t in sorted(table_refs - WHITELISTED_TABLES):
        errors.append(f"UNKNOWN_TABLE: '{t}' is not in the whitelisted tables")

    scoped_refs = table_refs & PROPERTY_SCOPED_TABLES
    if scoped_refs:
        # Text-level occurrence count, not a real parse: requires at least as many property_id
        # filter occurrences as property-scoped table references. Flags a self-join whose second
        # alias is scoped via equality with an already-filtered alias, rather than its own literal filter.
        scoped_ref_count = sum(
            len(re.findall(rf'\b(?:FROM|JOIN)\s+(?:\w+\.)?{re.escape(t)}\b', sql, re.IGNORECASE))
            for t in scoped_refs
        )
        filter_count = len(re.findall(rf'(?:\w+\.)?property_id\s*=\s*{property_id}\b', sql, re.IGNORECASE))
        if filter_count < scoped_ref_count:
            errors.append(
                f"PROPERTY_FILTER: property_id = {property_id} filter must appear on every reference "
                f"to a property-scoped table ({scoped_ref_count} reference(s) found, {filter_count} filter(s) found)"
            )

    stripped = sql.strip()
    if not (re.match(r'^SELECT\b', stripped, re.IGNORECASE) or
            re.match(r'^WITH\s+\w+\s+AS\s*\(', stripped, re.IGNORECASE)):
        errors.append("NOT_SELECT: query must start with SELECT or WITH <name> AS (")

    return len(errors) == 0, errors


# ── Result Validator ──────────────────────────────────────────────────────────

_REVENUE_KEYWORDS = {"revenue", "adr", "revpar", "rate_per_night", "net_rate"}
_EXEMPT_KEYWORDS = {"diff", "variance", "change", "pct"}
_RATE_COLUMNS = {"cancellation_rate", "no_show_rate", "commission_rate", "occupancy_rate"}
_PCT_COLUMNS = {"pct_change", "pct_diff"}


def validate_results(rows: list[dict]) -> tuple[bool, list[str]]:
    warnings: list[str] = []

    if not rows:
        warnings.append(
            "EMPTY_RESULT: query returned zero rows for a category expected to return data"
        )
        return len(warnings) == 0, warnings

    for row in rows:
        if "rooms_sold" in row and "rooms_available" in row:
            try:
                sold = float(row["rooms_sold"])
                avail = float(row["rooms_available"])
                if sold > avail:
                    warnings.append(
                        f"ROOMS_OVERSOLD: rooms_sold ({sold}) > rooms_available ({avail}). "
                        f"Likely cause: join duplication or missing booking_status = 'checked_out' filter."
                    )
            except (TypeError, ValueError):
                pass

        for col, val in row.items():
            if val is None:
                continue
            try:
                num = float(val)
            except (TypeError, ValueError):
                continue

            col_lower = col.lower()

            if "occupancy" in col_lower:
                if not (0.0 <= num <= 1.0):
                    warnings.append(
                        f"OCCUPANCY_BOUNDS: '{col}' = {num} is outside valid range 0–1. "
                        f"Likely cause: wrong denominator or missing booking_status = 'checked_out' filter."
                    )
                continue

            if any(kw in col_lower for kw in _REVENUE_KEYWORDS):
                if not any(ex in col_lower for ex in _EXEMPT_KEYWORDS):
                    if num < 0:
                        warnings.append(
                            f"NEGATIVE_VALUE: '{col}' = {num} is negative. "
                            f"Likely cause: variance subtracted in wrong order."
                        )

            if col_lower in _RATE_COLUMNS:
                if not (0.0 <= num <= 100.0):
                    warnings.append(
                        f"RATE_BOUNDS: '{col}' = {num} is outside valid range 0-100."
                    )
            elif col_lower in _PCT_COLUMNS:
                if not (-100.0 <= num <= 100.0):
                    warnings.append(
                        f"PCT_BOUNDS: '{col}' = {num} is outside valid range -100-100."
                    )

    return len(warnings) == 0, warnings
