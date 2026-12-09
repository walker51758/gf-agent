"""A strategy may say which industries its book may hold, and the book obeys.

The gap this file closes: a proposal could describe weights, gates and a
cadence, but nothing about the pool.  "A strategy whose stocks are limited to
a few manufacturing industries" was not an answer the system could give,
because there was no field for it and no reader for the classification that
would decide it.

The rules the tests pin:

* the proposal names CITIC level-1 codes, and a code the run does not carry is
  refused rather than quietly selecting nothing;
* the classification in force on the decision date decides who may be held --
  a name that is re-classified between two rebalances is held while it was
  still in the industry the strategy asked for, and not after;
* a name with no classification on that date is not eligible, because it has
  no label to justify holding it;
* the book is thinner than the book size when the eligible names are fewer, and
  it is cash when there are none;
* a proposal that says nothing about industries keeps the whole universe, and a
  revision of a restricted strategy keeps the restriction;
* the restriction survives the node, the sidecar and the candidate the
  evaluator receives, so it cannot disappear between the prompt and the
  backtest.

No model is called: the proposal engine is driven by a stub that returns the
JSON the model would have returned.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from rdagent.scenarios.gf_quant.strategy.candidate import (
    BacktestSpec,
    CompositionSpec,
    GatingSpec,
    SignalSpec,
    StrategyCandidate,
)
from rdagent.scenarios.gf_quant.strategy.proposal import LLMStrategyProposalEngine
from rdagent.scenarios.gf_quant.strategy.search.data_cache import (
    SearchDataCache,
    synthetic_cache,
)
from rdagent.scenarios.gf_quant.strategy.search.engine import (
    Proposition,
    SearchEngine,
)
from rdagent.scenarios.gf_quant.strategy.search.evaluator import (
    LocalBacktestEvaluator,
    SearchEvaluation,
)
from rdagent.scenarios.gf_quant.strategy.search.industry import (
    CITIC_LEVEL1_NAMES,
    IndustryCatalog,
    IndustryIntervals,
    load_industry_intervals,
)
from rdagent.scenarios.gf_quant.strategy.search.tree import (
    TreeNode,
    configuration_hash,
    root_node,
    tree_node_from_payload,
)

SYMBOLS = tuple(f"S{index:03d}.XSHE" for index in range(12))
DATES = pd.bdate_range("2021-01-04", "2022-12-30")
WINDOW = ("2021-03-01", "2022-12-30")

#: The two manufacturing groups the cache itself settles: 机械 and 电力设备.
#: Both are read off the constituents their codes hold in the delivered cache
#: (中国中车 / 中国船舶 / 三一重工 and 宁德时代 / 隆基绿能 / 汇川技术).
MACHINERY = "CI26"
ELECTRICAL = "CI27"
BANK = "CI40"

#: A name that is in the price panel but in no industry file: it has no label
#: on any date, so it may never be held by a strategy that limits its pool.
UNLABELLED = "S010.XSHE"
#: A name whose classification starts after the window.
LATE = "S011.XSHE"
#: A name that is re-classified in the middle of the window: 机械 until
#: 2022-06-30, 电力设备 from 2022-07-01.
RECLASSIFIED = "S006.XSHE"
#: The bank: the best-scoring name in the unfiltered book, and never in a
#: restricted one.
OUTSIDE = "S007.XSHE"


def _write_industries(root: Path) -> None:
    """The cache classification file, written the way the loader reads it."""

    rows = []
    for symbol in ("S000.XSHE", "S001.XSHE", "S002.XSHE", "S003.XSHE"):
        rows.append((symbol, "2019-12-02", "2200-12-30", MACHINERY))
    for symbol in ("S004.XSHE", "S005.XSHE", "S008.XSHE"):
        rows.append((symbol, "2019-12-02", "2200-12-30", ELECTRICAL))
    rows.append((RECLASSIFIED, "2019-12-02", "2022-06-30", MACHINERY))
    rows.append((RECLASSIFIED, "2022-07-01", "2200-12-30", ELECTRICAL))
    rows.append((OUTSIDE, "2019-12-02", "2200-12-30", BANK))
    rows.append(("S009.XSHE", "2019-12-02", "2200-12-30", BANK))
    # A code the cache carries but no tradable name holds: an allowlist that
    # names it selects nothing, which is a cash book and not an error.
    rows.append(("X999.XSHE", "2019-12-02", "2200-12-30", "CI70"))
    rows.append((LATE, "2023-01-03", "2200-12-30", MACHINERY))
    frame = pd.DataFrame(rows, columns=["symbol", "beg_date", "end_date", "indus_code"])
    frame["level"] = "中信一级"
    frame["beg_date"] = pd.to_datetime(frame["beg_date"])
    frame["end_date"] = pd.to_datetime(frame["end_date"])
    frame.to_parquet(root / "industry_ci.parquet", engine="pyarrow", index=False)


@pytest.fixture(scope="module")
def cache(tmp_path_factory: pytest.TempPathFactory) -> SearchDataCache:
    root = tmp_path_factory.mktemp("industry_cache")
    built = synthetic_cache(root, symbols=SYMBOLS, dates=DATES, seed=41)
    _write_industries(root)
    return built


def _intervals(cache: SearchDataCache) -> IndustryIntervals:
    return load_industry_intervals(cache.root)


def _panel(cache: SearchDataCache, *, best: str) -> pd.DataFrame:
    """A factor panel where one name is the best on every date.

    The name is the one a restricted strategy must refuse, so the panel makes
    the exclusion visible: without the filter it is the first name in every
    book.
    """

    close = cache.close_wide()
    panel = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    panel[best] = 1.0
    return panel


def _evaluator(cache: SearchDataCache, *, best: str = OUTSIDE) -> LocalBacktestEvaluator:
    evaluator = LocalBacktestEvaluator(
        cache=cache, evaluation_start=WINDOW[0], evaluation_end=WINDOW[1]
    )
    evaluator.register_factor("probe", _panel(cache, best=best), 1)
    return evaluator


def _candidate(*, codes: tuple[str, ...], top_n: int = 3) -> StrategyCandidate:
    return StrategyCandidate(
        name="industry_probe",
        universe="csi_all",
        composition=CompositionSpec(top_n=top_n),
        factor_names=("probe",),
        rule="cross-sectional rank blend",
        backtest=BacktestSpec(),
        universe_industry_codes=codes,
    )


def _held(evaluation: Any) -> dict[pd.Timestamp, set[str]]:
    """The names held on each day of the backtest."""

    weights = evaluation.weights
    held: dict[pd.Timestamp, set[str]] = {}
    for date in weights.index:
        row = weights.loc[date]
        held[date] = {str(symbol) for symbol in row.index if float(row[symbol]) > 1e-12}
    return held


def _decision_for(evaluator: LocalBacktestEvaluator, date: pd.Timestamp) -> pd.Timestamp | None:
    """The decision the book held on a day came from.

    The target decided on a date is executed on the next trading day, so the
    book on a day is the one the previous decision produced.
    """

    decisions = [day for day in evaluator.rebalance_dates if day < date]
    return decisions[-1] if decisions else None


# ---- the classification itself --------------------------------------------


def test_the_classification_in_force_on_the_date_decides(cache: SearchDataCache) -> None:
    """A name that changes industry is eligible on one side of the change."""

    intervals = _intervals(cache)
    dates = pd.DatetimeIndex(["2022-06-30", "2022-07-01"])

    machinery = intervals.mask([MACHINERY], index=dates, columns=SYMBOLS)
    electrical = intervals.mask([ELECTRICAL], index=dates, columns=SYMBOLS)

    assert bool(machinery.at[pd.Timestamp("2022-06-30"), RECLASSIFIED])
    assert not bool(machinery.at[pd.Timestamp("2022-07-01"), RECLASSIFIED])
    assert not bool(electrical.at[pd.Timestamp("2022-06-30"), RECLASSIFIED])
    assert bool(electrical.at[pd.Timestamp("2022-07-01"), RECLASSIFIED])


def test_a_name_without_a_classification_is_never_eligible(cache: SearchDataCache) -> None:
    """No label on that date means the name is not in the pool."""

    intervals = _intervals(cache)
    dates = pd.DatetimeIndex(["2021-06-30", "2022-12-30"])

    mask = intervals.mask([MACHINERY, ELECTRICAL, BANK], index=dates, columns=SYMBOLS)

    assert not bool(mask[UNLABELLED].any())
    assert not bool(mask[LATE].any())


def test_a_code_the_cache_does_not_carry_is_refused(cache: SearchDataCache) -> None:
    """A code outside the cache would select nothing, so it is refused."""

    intervals = _intervals(cache)

    with pytest.raises(ValueError, match="industry code the run does not carry"):
        intervals.mask(["CI999"], index=pd.DatetimeIndex(["2022-06-30"]), columns=SYMBOLS)


def test_a_cache_without_the_classification_file_says_so(tmp_path: Path) -> None:
    """A filter that cannot be resolved is unavailable, not unfiltered."""

    with pytest.raises(FileNotFoundError, match="industry_ci.parquet"):
        load_industry_intervals(tmp_path)


def test_the_file_is_read_once_per_file(cache: SearchDataCache) -> None:
    """Two readers of one file is two chances to disagree about what it says."""

    first = load_industry_intervals(cache.root)
    second = load_industry_intervals(cache.root)

    assert first is second


# ---- the proposal ----------------------------------------------------------


class _StubBackend:
    """The model, without the model."""

    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload
        self.calls: list[dict[str, Any]] = []

    def build_messages_and_create_chat_completion(self, **kwargs: Any) -> str:
        self.calls.append(kwargs)
        return json.dumps(self.payload)


def _compliant() -> dict[str, Any]:
    return {
        "name": "compliant",
        "hypothesis": "one factor",
        "factor_names": ["a"],
        "rule": "equal rank blend then top 8",
        "top_n": 8,
        "weighting": "equal",
    }


def _context(base_strategy: dict[str, Any] | None = None) -> Any:
    from rdagent.scenarios.gf_quant.strategy.orchestrator import StrategyProposalContext
    from rdagent.scenarios.gf_quant.strategy.snapshot import (
        FactorSnapshotItem,
        FactorWorkingSet,
        working_set_id_for,
    )

    factor = FactorSnapshotItem(
        factor_id="f0",
        name="a",
        family="fundamental",
        expression="cs_rank(a)",
        eligibility_tier="core",
        eligibility_reason="core factor",
        artifact_path="G:/artifacts/a.parquet",
        artifact_checksum="0" * 64,
        direction=1,
        theme="",
        intended_role="",
        correlation_cluster="",
        quality_score=0.0,
        stability_score=0.0,
        metrics_json="{}",
        source_updated_at="2023-12-31",
    )
    return StrategyProposalContext(
        epoch_id="epoch_001",
        trial_index=1,
        data_cutoff="2023-12-31",
        snapshot_id="snapshot",
        working_set=FactorWorkingSet(
            working_set_id=working_set_id_for("checksum", ["f0"], 1, 0),
            snapshot_id="snapshot",
            snapshot_checksum="checksum",
            core_limit=1,
            conditional_limit=0,
            factors=(factor,),
        ),
        prior_outcomes=(),
        base_strategy=base_strategy,
    )


def test_the_prompt_offers_the_industries_the_cache_carries(cache: SearchDataCache) -> None:
    """The model can only name a code it has been shown."""

    catalog = IndustryCatalog.from_cache(cache.root)
    backend = _StubBackend(_compliant())

    LLMStrategyProposalEngine(backend, industry_catalog=catalog)(_context())

    prompt = backend.calls[0]["user_prompt"]
    assert "universe_industry_codes" in prompt
    assert MACHINERY + " " + CITIC_LEVEL1_NAMES[MACHINERY] in prompt
    assert ELECTRICAL + " " + CITIC_LEVEL1_NAMES[ELECTRICAL] in prompt


def test_a_proposal_naming_industries_keeps_them_on_the_candidate() -> None:
    backend = _StubBackend({**_compliant(), "universe_industry_codes": [MACHINERY, ELECTRICAL]})

    candidate = LLMStrategyProposalEngine(backend)(_context())

    assert candidate.universe_industry_codes == (MACHINERY, ELECTRICAL)
    assert candidate.as_payload()["universe_industry_codes"] == [MACHINERY, ELECTRICAL]


def test_a_proposal_naming_no_industries_keeps_the_whole_universe() -> None:
    """The field is optional, and an absent one leaves the payload as it was."""

    backend = _StubBackend(_compliant())

    candidate = LLMStrategyProposalEngine(backend)(_context())

    assert candidate.universe_industry_codes == ()
    assert "universe_industry_codes" not in candidate.as_payload()


def test_a_proposal_naming_a_code_the_run_does_not_carry_is_refused() -> None:
    backend = _StubBackend({**_compliant(), "universe_industry_codes": ["CI999"]})

    with pytest.raises(ValueError, match="industry code the run does not carry"):
        LLMStrategyProposalEngine(backend)(_context())


def test_a_revision_that_names_no_industries_keeps_the_pool_it_revises() -> None:
    """A revision cannot widen the stock pool by saying nothing about it."""

    backend = _StubBackend(_compliant())
    context = _context(base_strategy={"universe_industry_codes": [MACHINERY]})

    candidate = LLMStrategyProposalEngine(backend)(context)

    assert candidate.universe_industry_codes == (MACHINERY,)


# ---- the book --------------------------------------------------------------


def _eligible_on(
    intervals: IndustryIntervals,
    codes: tuple[str, ...],
    day: pd.Timestamp,
    columns: tuple[str, ...] | list[str],
) -> set[str]:
    """The names the pool holds on one decision date."""

    mask = intervals.mask(codes, index=pd.DatetimeIndex([day]), columns=list(columns))
    row = mask.loc[day]
    return {str(symbol) for symbol in row.index if bool(row[symbol])}


def test_the_book_holds_only_names_from_the_named_industries(cache: SearchDataCache) -> None:
    """The name the filter excludes is the best-scoring one, and it is not held."""

    evaluator = _evaluator(cache)
    intervals = _intervals(cache)

    restricted = evaluator(_candidate(codes=(MACHINERY, ELECTRICAL)))
    unrestricted = evaluator(_candidate(codes=()))

    held = _held(restricted)
    assert held
    for date, names in held.items():
        if not names:
            # Before the first decision there is nothing held, and nothing to
            # check: the book is cash until the first rebalance.
            continue
        decision = _decision_for(evaluator, date)
        assert decision is not None
        eligible = _eligible_on(intervals, (MACHINERY, ELECTRICAL), decision, SYMBOLS)
        assert names <= eligible, f"{date} held {sorted(names - eligible)}"

    # The control: without the filter the same panel puts the bank first.
    unrestricted_names = {name for names in _held(unrestricted).values() for name in names}
    assert OUTSIDE in unrestricted_names
    restricted_names = {name for names in held.values() for name in names}
    assert OUTSIDE not in restricted_names


def test_a_name_re_classified_between_two_rebalances_is_held_then_sold(cache: SearchDataCache) -> None:
    """The decision is taken with the classification that was in force that day."""

    evaluator = _evaluator(cache)

    # 机械 alone: the name is in that industry until 2022-06-30 and in none of
    # the allowed ones afterwards.
    evaluation = evaluator(_candidate(codes=(MACHINERY,), top_n=8))

    held = _held(evaluation)
    before = [date for date in held if date < pd.Timestamp("2022-07-01")]
    after = [date for date in held if date >= pd.Timestamp("2022-08-01")]
    assert before and after
    assert any(RECLASSIFIED in held[date] for date in before)
    assert all(RECLASSIFIED not in held[date] for date in after)


def test_a_book_thinner_than_its_size_is_held_as_thin(cache: SearchDataCache) -> None:
    """Fewer eligible names than the book size means a thinner book."""

    evaluator = _evaluator(cache)

    evaluation = evaluator(_candidate(codes=(MACHINERY,), top_n=8))

    held = _held(evaluation)
    counts = {len(names) for names in held.values() if names}
    assert counts
    # Four names carry 机械 over the window, plus the one that was still in it
    # until 2022-06-30 -- and never the eight the book size asked for.
    assert max(counts) <= 5
    assert max(counts) < 8
    invested = evaluation.weights.abs().sum(axis=1)
    # The engine divides the book among the names it could select, so a thin
    # book is fully invested in fewer names rather than partly in cash.
    assert float(invested.max()) == pytest.approx(1.0, abs=1e-6)


def test_an_allowlist_that_matches_nobody_holds_cash(cache: SearchDataCache) -> None:
    """A known code with no tradable name is an empty book, not an error."""

    evaluator = _evaluator(cache)

    evaluation = evaluator(_candidate(codes=("CI70",)))

    assert all(not names for names in _held(evaluation).values())
    invested = evaluation.weights.abs().sum(axis=1)
    assert float(invested.max()) == 0.0  # the book is cash


def test_the_evaluation_of_an_unrestricted_book_is_unchanged(cache: SearchDataCache) -> None:
    """The filter is off unless it is asked for."""

    evaluator = _evaluator(cache)

    evaluation = evaluator(_candidate(codes=()))

    held = _held(evaluation)
    assert OUTSIDE in {name for names in held.values() for name in names}


# ---- the node, the sidecar and the candidate -------------------------------


def _node(codes: tuple[str, ...]) -> TreeNode:
    signal = SignalSpec()
    gating = GatingSpec()
    composition = CompositionSpec(top_n=8)
    return TreeNode(
        node_id="n0001",
        path=("root:a",),
        factor_names=("probe",),
        signal=signal,
        gating=gating,
        composition=composition,
        config_hash=configuration_hash(
            ("probe",),
            signal=signal,
            gating=gating,
            composition=composition,
            universe_industry_codes=codes,
        ),
        universe_industry_codes=codes,
    )


def test_a_node_keeps_its_industries_across_the_sidecar() -> None:
    """A restored node must not lose the pool it was restricted to."""

    node = _node((MACHINERY, ELECTRICAL))

    payload = node.as_payload()
    assert payload["universe_industry_codes"] == [MACHINERY, ELECTRICAL]

    restored = tree_node_from_payload(payload)
    assert restored.universe_industry_codes == (MACHINERY, ELECTRICAL)
    assert restored.strategy_record()["universe_industry_codes"] == [MACHINERY, ELECTRICAL]


def test_a_node_without_industries_keeps_the_payload_layout_it_had() -> None:
    node = _node(())

    payload = node.as_payload()

    assert "universe_industry_codes" not in payload
    assert tree_node_from_payload(payload).universe_industry_codes == ()


def test_two_books_with_different_pools_are_two_configurations() -> None:
    """A book limited to a few industries is not the same book as one that is not."""

    restricted = configuration_hash(
        ("probe",),
        signal=SignalSpec(),
        gating=GatingSpec(),
        composition=CompositionSpec(top_n=8),
        universe_industry_codes=(MACHINERY,),
    )
    unrestricted = configuration_hash(
        ("probe",),
        signal=SignalSpec(),
        gating=GatingSpec(),
        composition=CompositionSpec(top_n=8),
    )

    assert restricted != unrestricted


def test_a_child_keeps_the_industries_its_parent_may_hold() -> None:
    """The engine is the last place that can hold the line."""

    class _Source:
        def __init__(self) -> None:
            self.seeds = [
                Proposition(
                    kind="seed",
                    label="seed:a",
                    factor_names=("a",),
                    signal=SignalSpec(),
                    gating=GatingSpec(),
                    composition=CompositionSpec(top_n=8),
                    universe_industry_codes=(MACHINERY,),
                )
            ]

        def seed_roots(self, count):
            return list(self.seeds[:count])

        def expand(self, node, k):
            # The proposals say nothing about the pool.
            return [
                Proposition(
                    kind="factor_edit",
                    label="e1",
                    factor_names=("a", "b"),
                    signal=SignalSpec(),
                    gating=GatingSpec(),
                    composition=CompositionSpec(top_n=8),
                ),
                Proposition(
                    kind="factor_edit",
                    label="e2",
                    factor_names=("a", "c"),
                    signal=SignalSpec(),
                    gating=GatingSpec(),
                    composition=CompositionSpec(top_n=8),
                ),
            ][:k]

    class _Fixed:
        def __call__(self, candidate) -> SearchEvaluation:
            return SearchEvaluation(
                own_q=0.05,
                measurement_valid=True,
                gate_passed=True,
                gate_failures=(),
                metrics={
                    "excess_annualized_return": 0.05,
                    "observations": 400,
                    "avg_holdings": 8.0,
                },
            )

    engine = SearchEngine(evaluate=_Fixed(), proposals=_Source(), total_credits=10)
    root = root_node()
    engine.seed_root(root, seed_branches=True)
    leaf = engine.nodes[root.children["seed:a"]]

    children = engine.expand(leaf)

    assert children
    assert children[0].universe_industry_codes == (MACHINERY,)


# ---- the delivered cache ---------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[3]
DELIVERED_CACHE = REPO_ROOT / "git_ignore_folder" / "gf_quant" / "search_cache_csi_all_share_2020_2024"


def _delivered() -> Path:
    if not (DELIVERED_CACHE / "manifest.json").exists():
        pytest.skip("the CSI All Share cache has not been delivered on this machine")
    return DELIVERED_CACHE


def test_the_delivered_cache_carries_the_two_manufacturing_industries() -> None:
    """The vocabulary the prompt offers is the one the cache really holds."""

    catalog = IndustryCatalog.from_cache(_delivered())

    assert MACHINERY in catalog.codes
    assert ELECTRICAL in catalog.codes
    assert catalog.name_of(MACHINERY) == CITIC_LEVEL1_NAMES[MACHINERY]
    assert catalog.name_of(ELECTRICAL) == CITIC_LEVEL1_NAMES[ELECTRICAL]


def test_the_delivered_cache_resolves_a_real_name_to_its_industry() -> None:
    """The two names a reader can check without the vendor."""

    intervals = load_industry_intervals(_delivered())
    day = pd.Timestamp("2023-06-30")
    names = ["600031.XSHG", "601012.XSHG", "000001.XSHE"]

    machinery = intervals.mask([MACHINERY], index=pd.DatetimeIndex([day]), columns=names)
    electrical = intervals.mask([ELECTRICAL], index=pd.DatetimeIndex([day]), columns=names)

    assert bool(machinery.at[day, "600031.XSHG"])  # 三一重工
    assert bool(electrical.at[day, "601012.XSHG"])  # 隆基绿能
    assert not bool(machinery.at[day, "000001.XSHE"])  # 平安银行 is not 机械
    assert not bool(electrical.at[day, "000001.XSHE"])


def test_the_delivered_cache_book_holds_only_the_named_industries() -> None:
    """The real run: the best-scoring name is a bank, and it is not held."""

    cache = SearchDataCache(_delivered())
    evaluator = LocalBacktestEvaluator(
        cache=cache, evaluation_start="2023-01-03", evaluation_end="2023-12-29"
    )
    window = evaluator.full_close.loc["2023-01-03":"2023-12-29"]
    panel = pd.DataFrame(0.0, index=window.index, columns=window.columns)
    panel["000001.XSHE"] = 1.0
    evaluator.register_factor("probe", panel, 1)

    restricted = evaluator(_candidate(codes=(MACHINERY, ELECTRICAL), top_n=5))
    unrestricted = evaluator(_candidate(codes=(), top_n=5))

    intervals = load_industry_intervals(cache.root)
    held = _held(restricted)
    assert held
    for date, names in held.items():
        if not names:
            continue
        decision = _decision_for(evaluator, date)
        assert decision is not None
        eligible = _eligible_on(
            intervals, (MACHINERY, ELECTRICAL), decision, list(evaluator.returns.columns)
        )
        assert names <= eligible, f"{date} held {sorted(names - eligible)}"

    restricted_names = {name for names in held.values() for name in names}
    assert "000001.XSHE" not in restricted_names
    unrestricted_names = {name for names in _held(unrestricted).values() for name in names}
    assert "000001.XSHE" in unrestricted_names
