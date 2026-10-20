"""Which factor-expression fields a cache can actually compute, from the disk.

The factor prompt used to carry a fixed hand-written vocabulary: eight
price/volume names and nine financial ones.  Two failures came out of that.

* **The prompt was narrower than the executor.**  ``scripts/gf_quant_remote_worker.py``
  accepts twenty direct fields (adjusted and raw bars, shares, market values and
  the four valuation ratios) and any ``<table>__<field>`` in three financial
  tables.  A model cannot write a field it was never shown, so the wider
  vocabulary was unreachable by construction.
* **The prompt was also wider than the disk.**  Every name it offered turned a
  legal proposal into a missing-file error, and the error surfaced only after the
  factor had been proposed.

So the vocabulary is now *derived*: :data:`EXECUTOR_DIRECT_FIELDS` and
:data:`EXECUTOR_FINANCIAL_TABLES` describe what the executor can parse, and
:func:`available_fields` intersects that with what the cache directory holds.
The prompt is rendered from the intersection, and the check happens once per run
instead of once per failed candidate.

Three deliberate choices:

**The set is not a second copy of the executor's list.**  It is read from the
worker module itself when that module can be loaded, and only the module-level
fallback below is hand-written.  A field added to the executor therefore shows up
here without an edit, which is the only version of this that stays true.
:func:`executor_vocabulary` reports which source answered.

**A financial table contributes the fields it actually carries.**  The wide
``FINANCIAL_FIELDS`` mapping in :mod:`fundamental_cache` is the pull's vocabulary
and is deliberately larger than any one cached table; the file's own ``factor``
column is the truth for that cache.

**Industry is its own field.**  ``industry`` is a direct field to the executor
but comes from a classification file rather than a panel, so it is listed
separately in the availability record and named in the prompt with its identity
(中信一级) so an expression can say which classification it means.

The module carries no evaluation logic.  It answers "what may an expression
name", and the executor answers "did it compute" -- two questions that used to be
answered by the same hand-written list.
"""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from rdagent.scenarios.gf_quant.strategy.search.fundamental_cache import (
    FINANCIAL_FIELDS,
    INDUSTRY_FILE,
)

#: The executor's direct-field set, as a fallback when the worker module cannot
#: be loaded.  Mirrors ``scripts/gf_quant_remote_worker.py``'s ``DIRECT_FIELDS``;
#: :func:`executor_vocabulary` prefers the live module and only falls back here.
EXECUTOR_DIRECT_FIELDS: tuple[str, ...] = (
    "adjclose",
    "adjhigh",
    "adjlow",
    "adjopen",
    "amount",
    "close",
    "floatshare",
    "fmv",
    "high",
    "industry",
    "low",
    "mv",
    "open",
    "pb",
    "pe",
    "ps",
    "totalshare",
    "turnover",
    "volume",
    "yclose",
)

#: Financial tables an expression may address through ``<table>__<field>``.
EXECUTOR_FINANCIAL_TABLES: tuple[str, ...] = ("balance", "income", "cashflow")

#: The classification ``industry`` means here.  Named in the prompt so an
#: expression's author knows which taxonomy the grouping uses.
INDUSTRY_IDENTITY = "中信一级"

_WORKER_MODULE_NAME = "gf_quant_remote_worker"
_WORKER_RELATIVE_PATH = Path("scripts") / "gf_quant_remote_worker.py"


def repository_root() -> Path:
    """The repository root, resolved from this file and checked against a marker."""

    root = Path(__file__).resolve().parents[5]
    if not (root / "rdagent" / "scenarios" / "gf_quant").is_dir():
        raise RuntimeError(f"cannot locate the repository root from {__file__}: tried {root}")
    return root


def executor_vocabulary(worker_path: Path | None = None) -> tuple[tuple[str, ...], tuple[str, ...], str]:
    """``(direct fields, financial tables, source)`` from the executor itself.

    The worker is a script rather than an installed module, so it is loaded from
    its path the same way :mod:`factor_eval` loads it, and once per process.  A
    load failure is not fatal: the prompt vocabulary then falls back to the
    constants above, and ``source`` says so, so a drift between the two is a fact
    a run can be inspected for rather than a silent divergence.
    """

    module = sys.modules.get(_WORKER_MODULE_NAME)
    if module is not None and hasattr(module, "DIRECT_FIELDS"):
        return (
            tuple(sorted(str(name) for name in module.DIRECT_FIELDS)),
            tuple(sorted(str(name) for name in module.FINANCIAL_TABLES)),
            "executor_module",
        )
    path = worker_path or repository_root() / _WORKER_RELATIVE_PATH
    try:
        spec = importlib.util.spec_from_file_location(_WORKER_MODULE_NAME, path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"unable to load {path}")
        loaded = importlib.util.module_from_spec(spec)
        sys.modules[_WORKER_MODULE_NAME] = loaded
        spec.loader.exec_module(loaded)
        return (
            tuple(sorted(str(name) for name in loaded.DIRECT_FIELDS)),
            tuple(sorted(str(name) for name in loaded.FINANCIAL_TABLES)),
            "executor_module",
        )
    except Exception:  # noqa: BLE001 - the fallback is the point of this branch
        # The name may have been half-registered by the failed load; leaving it
        # there would make the next caller's ``sys.modules`` lookup return a
        # partially executed module.
        if _WORKER_MODULE_NAME in sys.modules and not hasattr(
            sys.modules[_WORKER_MODULE_NAME], "DIRECT_FIELDS"
        ):
            sys.modules.pop(_WORKER_MODULE_NAME, None)
        return EXECUTOR_DIRECT_FIELDS, EXECUTOR_FINANCIAL_TABLES, "module_constant_fallback"


def financial_table_fields(root: str | Path, table: str) -> tuple[str, ...]:
    """The DSL field names a cached financial table actually carries.

    Read from the file's ``factor`` column rather than from
    :data:`FINANCIAL_FIELDS`, because the pull's vocabulary is wider than any one
    table: offering a name the table does not hold is exactly the missing-file
    failure this module exists to remove.  An unreadable or malformed table
    yields no fields, and the reason is recorded by the caller, not swallowed
    here -- an empty answer means "this table offers nothing", which is true.
    """

    path = Path(root) / f"{table}.parquet"
    if not path.is_file():
        return ()
    try:
        frame = pd.read_parquet(path, columns=["factor"], engine="pyarrow")
    except Exception:
        return ()
    if "factor" not in frame.columns:
        return ()
    return tuple(sorted({f"{table}__{str(value)}" for value in frame["factor"].dropna().unique()}))


@dataclass(frozen=True)
class FieldCatalog:
    """The fields one run may prompt with, and why each absent one is absent."""

    direct: tuple[str, ...]
    financial: dict[str, tuple[str, ...]]
    industry: str | None
    #: Every field the executor accepts that this cache cannot serve, with the
    #: condition that dropped it.  The report lists these; nothing filters on
    #: them silently.
    absent: dict[str, str]
    #: ``executor_module`` or ``module_constant_fallback``; see
    #: :func:`executor_vocabulary`.
    vocabulary_source: str = "executor_module"
    #: The cache directory this was read from, for the report.
    root: str = ""

    @property
    def financial_fields(self) -> tuple[str, ...]:
        return tuple(name for table in self.financial.values() for name in table)

    def all_fields(self) -> tuple[str, ...]:
        names = [*self.direct, *self.financial_fields]
        if self.industry is not None:
            names.append(self.industry)
        return tuple(names)

    def allows(self, name: str) -> bool:
        """Whether an expression may name this field in this run."""

        return name in set(self.all_fields())

    def as_payload(self) -> dict[str, Any]:
        return {
            "direct_fields": list(self.direct),
            "financial_fields": list(self.financial_fields),
            "financial_by_table": {table: list(names) for table, names in self.financial.items()},
            "industry_field": self.industry,
            "absent_fields": dict(self.absent),
            "vocabulary_source": self.vocabulary_source,
            "cache_root": self.root,
        }


def field_catalog(
    root: str | Path,
    *,
    worker_path: Path | None = None,
    required: Sequence[str] = (),
) -> FieldCatalog:
    """Intersect the executor's vocabulary with what ``root`` actually holds.

    ``required`` names fields a caller depends on regardless of what this cache
    offers (the tests pin ``adjclose`` that way).  A required field that is
    absent is named in ``absent`` like any other, so the caller sees the gap
    before the first candidate fails on it.
    """

    base = Path(root)
    direct_names, tables, source = executor_vocabulary(worker_path)
    absent: dict[str, str] = {}
    direct: list[str] = []
    industry: str | None = None
    for name in direct_names:
        if name == "industry":
            if (base / INDUSTRY_FILE).is_file():
                industry = name
            else:
                absent[name] = f"{INDUSTRY_FILE} is not in the cache"
            continue
        if (base / f"{name}.parquet").is_file():
            direct.append(name)
        else:
            absent[name] = f"{name}.parquet is not in the cache"

    financial: dict[str, tuple[str, ...]] = {}
    for table in tables:
        names = financial_table_fields(base, table)
        if names:
            financial[table] = names
        else:
            absent[f"{table}__*"] = (
                f"{table}.parquet is absent or carries no rows; "
                f"{len(FINANCIAL_FIELDS.get(table, {}))} DSL names would be unservable"
            )

    for name in required:
        if name not in direct and name not in financial and name != industry:
            absent.setdefault(name, "required by the caller but not offered by this cache")

    return FieldCatalog(
        direct=tuple(direct),
        financial=financial,
        industry=industry,
        absent=absent,
        vocabulary_source=source,
        root=str(base),
    )


def render_prompt_block(catalog: FieldCatalog) -> str:
    """The field list as the factor prompt shows it, grouped by family.

    Only what the cache can serve is listed.  A block that named an absent field
    would be worse than no block at all: the model would use it, and the failure
    would land on the candidate rather than on the wiring.
    """

    lines: list[str] = []
    if catalog.direct:
        lines.append("可直接引用的字段：" + "、".join(catalog.direct))
    for table, names in catalog.financial.items():
        if names:
            lines.append(f"{table} 表可用字段：" + "、".join(names))
    if catalog.industry:
        lines.append(f"行业字段：{catalog.industry}（{INDUSTRY_IDENTITY}分类）")
    if not lines:
        lines.append("当前缓存没有任何可用字段；不要生成因子表达式。")
    return "\n".join(lines)
