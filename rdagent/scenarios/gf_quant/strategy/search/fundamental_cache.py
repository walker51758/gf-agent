"""Point-in-time financial and industry panels for the search cache.

``data_cache`` writes the price panels the backtest reads; this module writes the
two remaining families the factor DSL is prompted with.  Both land in the same
cache directory, under the exact file names and layouts
``scripts/gf_quant_remote_worker.py`` already loads, so a search reads them
through the existing ``PanelLoader`` with no adapter in between:

* ``balance.parquet`` / ``income.parquet`` / ``cashflow.parquet`` -- long format
  with one row per ``(announcement, report period, symbol, field)``:
  ``dt`` (announcement date), ``report`` (accounting period end), ``symbol``,
  ``factor`` (the DSL's field name) and ``value``;
* ``industry_ci.parquet`` -- classification intervals, ``symbol`` / ``beg_date``
  / ``end_date`` / ``indus_code`` / ``level``, which the loader expands onto the
  trading calendar.

Two deliberate mappings sit between rqdatac and the DSL:

* **field names.** The DSL splits a financial field into ``<table>__<name>``, and
  the name is the DSL's, not rqdatac's: ``parent_equity`` is rqdatac's
  ``equity_parent_company`` and ``net_oper_cash_flow`` is
  ``cash_flow_from_operating_activities``.  :data:`FINANCIAL_FIELDS` is that
  table, and both directions are exercised by the tests.  A name the DSL is
  prompted with but this table does not map stays a missing-file error, so the
  table is kept wider than the prompt.
* **industry codes.** ``PanelLoader`` requires CITIC level-1 codes that start
  with ``CI`` (the remote dump's namespace, e.g. ``CI005001``) and rejects
  anything else.  rqdatac returns its own numeric codes (``40`` for banks) with
  no public crosswalk to the index codes, so the codes are written as
  ``CI`` + the numeric code.  The operators only group by this column within a
  date, so the namespace is arbitrary as long as it is stable and unique per
  level-1 group -- which it is -- but it is *not* the remote dump's namespace and
  must not be compared against it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from rdagent.scenarios.gf_quant.strategy.search.data_cache import (
    _require_rqdatac,  # the same licence check the price pull uses
)

FINANCIAL_TABLES = ("balance", "income", "cashflow")

# DSL field name -> rqdatac PIT field name, per table.  Every rqdatac name here
# was checked against the field list ``get_pit_financials_ex`` itself rejects
# unknown names with, so a rename upstream fails in this table rather than as an
# empty file during an evaluation.
FINANCIAL_FIELDS: dict[str, dict[str, str]] = {
    "balance": {
        "total_assets": "total_assets",
        "total_liabilities": "total_liabilities",
        "total_equity": "total_equity",
        "parent_equity": "equity_parent_company",
        "current_assets": "current_assets",
        "current_liabilities": "current_liabilities",
        "non_current_assets": "non_current_assets",
        "non_current_liabilities": "non_current_liabilities",
        "total_fixed_assets": "total_fixed_assets",
        "inventory": "inventory",
        "intangible_assets": "intangible_assets",
        "goodwill": "goodwill",
        "notes_payable": "notes_payable",
        "accts_payable": "accts_payable",
        "short_term_loans": "short_term_loans",
        "long_term_loans": "long_term_loans",
        "bond_payable": "bond_payable",
        "undistributed_profit": "undistributed_profit",
        "capital_reserve": "capital_reserve",
        "surplus_reserve": "surplus_reserve",
        "paid_in_capital": "paid_in_capital",
        "minority_interest": "minority_interest",
        "cash_equivalent": "cash_equivalent",
        "net_accts_receivable": "net_accts_receivable",
        "bill_receivable": "bill_receivable",
    },
    "income": {
        "net_profit": "net_profit",
        "net_profit_parent_company": "net_profit_parent_company",
        "net_profit_deduct_non_recurring_pnl": "net_profit_deduct_non_recurring_pnl",
        "non_recurring_pnl": "non_recurring_pnl",
        "minority_profit": "minority_profit",
        "revenue": "revenue",
        "operating_revenue": "operating_revenue",
        "cost_of_goods_sold": "cost_of_goods_sold",
        "gross_profit": "gross_profit",
        "profit_from_operation": "profit_from_operation",
        "profit_before_tax": "profit_before_tax",
        "income_tax": "income_tax",
        "selling_expense": "selling_expense",
        "ga_expense": "ga_expense",
        "financing_expense": "financing_expense",
        "interest_expense": "interest_expense",
        "r_n_d": "r_n_d",
        "ebit": "ebit",
        "basic_earnings_per_share": "basic_earnings_per_share",
    },
    "cashflow": {
        "net_oper_cash_flow": "cash_flow_from_operating_activities",
        "cash_flow_from_operating_activities": "cash_flow_from_operating_activities",
        "cash_flow_from_investing_activities": "cash_flow_from_investing_activities",
        "cash_flow_from_financing_activities": "cash_flow_from_financing_activities",
        "cash_from_operating_activities": "cash_from_operating_activities",
        "cash_received_from_sales_of_goods": "cash_received_from_sales_of_goods",
        "cash_paid_for_goods_and_services": "cash_paid_for_goods_and_services",
        "cash_paid_for_employee": "cash_paid_for_employee",
        "fixed_asset_depreciation": "fixed_asset_depreciation",
        "cash_received_from_investors": "cash_received_from_investors",
        "cash_paid_for_dividend_and_interest": "cash_paid_for_dividend_and_interest",
    },
}

# rqdatac reports a report-period end as a quarter label; the worker aligns
# quarterly operators on ``report``, so it is stored as the period's last day.
_QUARTER_END = "Q"

INDUSTRY_FILE = "industry_ci.parquet"
INDUSTRY_SOURCE = "citics_2019"
INDUSTRY_LEVEL = "中信一级"
INDUSTRY_CODE_PREFIX = "CI"
INDUSTRY_OPEN_END = "2200-12-31"
FUNDAMENTALS_MANIFEST = "fundamentals_manifest.json"


@dataclass(frozen=True)
class FundamentalsManifest:
    """What the fundamental pull covered, per table, and how many calls it took."""

    symbols: tuple[str, ...]
    start_quarter: str
    end_quarter: str
    fields: dict[str, tuple[str, ...]]
    rows: dict[str, int]
    industry_groups: tuple[str, ...]
    api_calls: int

    def as_payload(self) -> dict[str, Any]:
        return {
            "symbols": list(self.symbols),
            "symbol_count": len(self.symbols),
            "start_quarter": self.start_quarter,
            "end_quarter": self.end_quarter,
            "fields": {table: list(names) for table, names in self.fields.items()},
            "field_count": sum(len(names) for names in self.fields.values()),
            "rows": dict(self.rows),
            "industry_groups": list(self.industry_groups),
            "industry_group_count": len(self.industry_groups),
            "api_calls": self.api_calls,
        }


def _quarter_end(label: str) -> pd.Timestamp:
    return pd.Period(str(label).lower(), freq=_QUARTER_END).end_time.normalize()


def fetch_financials(
    *,
    symbols: Sequence[str],
    start_quarter: str,
    end_quarter: str,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Pull one PIT batch per table and return it long, plus per-table row counts.

    One ``get_pit_financials_ex`` call per table: the endpoint reports the
    announcement date (``info_date``) alongside the report period, which is
    exactly the pair the worker's quarterly operators align on.  Pulling per
    symbol would multiply the call count by the universe size.
    """

    rqdatac = _require_rqdatac()
    rqdatac.init()

    frames: list[pd.DataFrame] = []
    rows: dict[str, int] = {}
    for table in FINANCIAL_TABLES:
        mapping = FINANCIAL_FIELDS[table]
        # The DSL writes the table as a prefix, so the same rqdatac column can
        # legitimately appear under two DSL names; de-duplicate the request and
        # fan the result back out afterwards.
        requested = sorted(set(mapping.values()))
        payload = rqdatac.get_pit_financials_ex(
            list(symbols),
            fields=requested,
            start_quarter=start_quarter,
            end_quarter=end_quarter,
        )
        if payload is None or payload.empty:
            raise ValueError(f"rqdatac returned an empty {table} frame for {start_quarter}..{end_quarter}")
        long = payload.reset_index()
        if "quarter" not in long.columns or "info_date" not in long.columns:
            raise ValueError(f"rqdatac {table} frame lacks quarter/info_date; got {sorted(map(str, long.columns))}")
        long = long.rename(columns={"order_book_id": "symbol"})
        long["report"] = long["quarter"].map(_quarter_end)
        long["dt"] = pd.to_datetime(long["info_date"]).dt.normalize()
        long = long.loc[long["dt"].notna()]
        table_frames = []
        for dsl_name, rq_name in mapping.items():
            if rq_name not in long.columns:
                raise ValueError(f"rqdatac {table} frame has no {rq_name!r} column; got {sorted(map(str, long.columns))}")
            part = long.loc[:, ["dt", "report", "symbol", rq_name]].rename(columns={rq_name: "value"})
            part.insert(1, "factor", dsl_name)
            part["update_time"] = part["dt"]
            table_frames.append(part)
        merged = pd.concat(table_frames, ignore_index=True)
        merged = merged.dropna(subset=["value"]).sort_values(["dt", "report", "factor", "symbol"], kind="mergesort")
        rows[table] = int(len(merged))
        frames.append(merged.assign(table=table))
    combined = pd.concat(frames, ignore_index=True)
    return combined, rows


def fetch_industry(*, symbols: Sequence[str], start: str, end: str) -> tuple[pd.DataFrame, tuple[str, ...], int]:
    """Pull CITIC level-1 membership intervals for the requested symbols.

    One call per level-1 group (30 of them) rather than one per date: the
    endpoint returns membership intervals directly, so the classification is
    exact instead of sampled between rebalancing dates.
    """

    rqdatac = _require_rqdatac()
    rqdatac.init()

    mapping = rqdatac.get_industry_mapping(source=INDUSTRY_SOURCE)
    groups = (
        mapping.loc[:, ["first_industry_code", "first_industry_name"]]
        .drop_duplicates()
        .sort_values("first_industry_code")
    )
    if groups.empty:
        raise ValueError(f"rqdatac returned no {INDUSTRY_SOURCE} industry groups")

    wanted = {str(symbol) for symbol in symbols}
    start_ts = pd.Timestamp(start).normalize()
    end_ts = pd.Timestamp(end).normalize()
    records: list[dict[str, Any]] = []
    codes: list[str] = []
    calls = 0
    for row in groups.itertuples(index=False):
        code = str(row.first_industry_code)
        changes = rqdatac.get_industry_change(code, source=INDUSTRY_SOURCE, level=1)
        calls += 1
        if changes is None or changes.empty:
            continue
        codes.append(f"{INDUSTRY_CODE_PREFIX}{code}")
        frame = changes.reset_index().rename(columns={"order_book_id": "symbol"})
        frame["beg_date"] = pd.to_datetime(frame["start_date"]).dt.normalize()
        # ``cancel_date`` is exclusive: on 2024-04-01 rqdatac already reports the
        # successor group for a symbol whose previous interval ends that day
        # (checked with ``get_instrument_industry`` on both sides of the
        # boundary).  ``PanelLoader`` treats ``end_date`` as inclusive, so the
        # cancel date is shifted back one day; without this the boundary day
        # belongs to two different level-1 groups and the loader rejects the
        # panel as an overlapping classification.
        frame["end_date"] = pd.to_datetime(frame["cancel_date"]).dt.normalize() - pd.Timedelta(days=1)
        frame.loc[frame["end_date"] >= pd.Timestamp(INDUSTRY_OPEN_END), "end_date"] = pd.Timestamp(INDUSTRY_OPEN_END)
        frame = frame.loc[frame["symbol"].astype(str).isin(wanted)]
        frame = frame.loc[(frame["beg_date"] <= end_ts) & (frame["end_date"] >= start_ts)]
        if frame.empty:
            continue
        frame = frame.assign(indus_code=f"{INDUSTRY_CODE_PREFIX}{code}", level=INDUSTRY_LEVEL)
        records.extend(frame.loc[:, ["symbol", "beg_date", "end_date", "indus_code", "level"]].to_dict("records"))
    if not records:
        raise ValueError(f"no {INDUSTRY_LEVEL} intervals overlap {start}..{end} for the requested symbols")
    panel = pd.DataFrame.from_records(records).sort_values(["symbol", "beg_date"], kind="mergesort")
    return panel.reset_index(drop=True), tuple(codes), calls


def update_fundamentals(
    root: str | Path,
    *,
    symbols: Sequence[str],
    start_quarter: str,
    end_quarter: str,
    industry_start: str,
    industry_end: str,
) -> FundamentalsManifest:
    """Pull both families and write them into ``root`` beside the price panels."""

    target = Path(root)
    target.mkdir(parents=True, exist_ok=True)

    financials, rows = fetch_financials(symbols=symbols, start_quarter=start_quarter, end_quarter=end_quarter)
    for table in FINANCIAL_TABLES:
        part = financials.loc[financials["table"] == table]
        part = part.drop(columns=["table"]).reset_index(drop=True)
        part.to_parquet(target / f"{table}.parquet", engine="pyarrow", index=False)

    industry, codes, industry_calls = fetch_industry(
        symbols=symbols, start=industry_start, end=industry_end
    )
    industry.to_parquet(target / INDUSTRY_FILE, engine="pyarrow", index=False)

    manifest = FundamentalsManifest(
        symbols=tuple(str(symbol) for symbol in symbols),
        start_quarter=start_quarter,
        end_quarter=end_quarter,
        fields={table: tuple(FINANCIAL_FIELDS[table]) for table in FINANCIAL_TABLES},
        rows=rows,
        industry_groups=codes,
        api_calls=len(FINANCIAL_TABLES) + industry_calls,
    )
    (target / FUNDAMENTALS_MANIFEST).write_text(
        json.dumps(manifest.as_payload(), ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return manifest
