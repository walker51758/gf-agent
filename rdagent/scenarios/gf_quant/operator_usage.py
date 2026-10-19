"""Operator-usage accounting for the GF factor arm.

One number per factor: the distinct DSL operators its expression calls.  The
unit is "this factor uses this operator", so a repeated call counts once -- a
frequency table that counted occurrences would rank an operator by how often a
proposal happens to nest it rather than by how many factors depend on it.

Kept away from the acceptance gate: nothing here changes a verdict, and the
counting is derived from the expression the record already stores, so the table
can be rebuilt for a historical registry instead of only for a live run.
"""

from __future__ import annotations

import ast
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

# The catalogue is imported on first use rather than at module scope: this
# module is imported by ``service``, and ``developer.coder`` reaches back into
# ``service`` through ``developer.__init__`` -> ``remote``.  A module-level import
# here therefore makes ``service`` unimportable on its own.  The catalogue is a
# frozen tuple of specs, so caching it for the process is safe.
_CATALOGUE: frozenset[str] | None = None


def _catalogue() -> frozenset[str]:
    global _CATALOGUE
    if _CATALOGUE is None:
        from rdagent.scenarios.gf_quant.developer.coder import OPERATORS

        _CATALOGUE = frozenset(OPERATORS)
    return _CATALOGUE


def factor_operators(expression: str) -> tuple[str, ...]:
    """The distinct catalogue operators an expression calls, sorted.

    An unparseable expression yields an empty tuple rather than raising: the
    value is a usage statistic, and a record whose expression never parsed has
    no operators to attribute.  Names outside the catalogue are dropped -- the
    local validator rejects them, so a stray name is evidence of a hand-built
    registry row, not of catalogue usage.
    """

    try:
        tree = ast.parse(str(expression), mode="eval")
    except (SyntaxError, ValueError):
        return ()
    called = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    return tuple(sorted(called & set(_catalogue())))


def summarise_operator_usage(
    units: Iterable[Sequence[str]],
    *,
    include_per_unit: bool = True,
) -> dict[str, Any]:
    """Frequency table over per-unit distinct operator sets.

    ``units`` is one entry per factor (or per strategy node), each holding that
    unit's distinct operator names.  Duplicates inside a unit are collapsed
    again here so a caller cannot inflate a count by passing a multiset.
    """

    per_unit = [tuple(sorted(set(unit))) for unit in units]
    counts: dict[str, int] = {}
    for unit in per_unit:
        for name in unit:
            counts[name] = counts.get(name, 0) + 1
    ordered = dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))
    summary: dict[str, Any] = {
        "units": len(per_unit),
        "units_with_operators": sum(1 for unit in per_unit if unit),
        "distinct_operators": len(counts),
        "catalogue_size": len(_catalogue()),
        "unused_operators": sorted(set(_catalogue()) - set(counts)),
        "operator_counts": ordered,
    }
    if include_per_unit:
        summary["per_unit"] = [list(unit) for unit in per_unit]
    return summary


def merge_operator_usage(summaries: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Combine several summaries by concatenating their per-unit lists."""

    units: list[Sequence[str]] = []
    for summary in summaries:
        units.extend(summary.get("per_unit", ()))
    return summarise_operator_usage(units)


def registry_operator_usage(records: Iterable[Any]) -> dict[str, Any]:
    """Per-factor operator sets read off factor registry records.

    The stored ``operators`` metadata is preferred when it is present; a record
    written before the accounting existed falls back to parsing its expression,
    so a historical registry and a live run tabulate the same way.  The count is
    "how many factors use this operator", one entry per factor, whatever its
    status -- a rejected factor still consumed the operator and still says
    something about what the proposal arm reaches for.
    """

    per_factor: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    by_status: dict[str, dict[str, int]] = {}
    for record in records:
        stored = None
        metadata = getattr(record, "metadata", None)
        if isinstance(metadata, Mapping):
            candidate = metadata.get("operators")
            if isinstance(candidate, (list, tuple)):
                stored = tuple(str(name) for name in candidate)
        operators = tuple(sorted(set(stored))) if stored is not None else factor_operators(
            getattr(record, "expression", "")
        )
        status = str(getattr(record, "status", "unknown"))
        for name in operators:
            counts[name] = counts.get(name, 0) + 1
            by_status.setdefault(status, {})
            by_status[status][name] = by_status[status].get(name, 0) + 1
        per_factor.append(
            {
                "factor_id": str(getattr(record, "factor_id", "")),
                "name": str(getattr(record, "name", "")),
                "family": str(getattr(record, "family", "")),
                "status": status,
                "operators": list(operators),
            }
        )
    return {
        "units": len(per_factor),
        "units_with_operators": sum(1 for entry in per_factor if entry["operators"]),
        "distinct_operators": len(counts),
        "catalogue_size": len(_catalogue()),
        "unused_operators": sorted(set(_catalogue()) - set(counts)),
        "operator_counts": dict(sorted(counts.items(), key=lambda item: (-item[1], item[0]))),
        "operator_counts_by_status": {
            status: dict(sorted(table.items(), key=lambda item: (-item[1], item[0])))
            for status, table in sorted(by_status.items())
        },
        "per_factor": per_factor,
    }
