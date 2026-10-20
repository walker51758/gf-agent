"""Factor panels for the factors the search actually selects.

The search's factor half ends with an artifact per accepted expression written by
:class:`~rdagent.scenarios.gf_quant.strategy.search.factor_eval.LocalRankICFactorEvaluator`,
and the registry row that names it.  The strategy half needs the same factor as a
date x symbol panel it can rank on.  Nothing in the local path joined the two, so
every node carrying an accepted factor reached
:meth:`LocalBacktestEvaluator.__call__` with a name that had no panel and was
rejected with ``ValueError: factors have no registered panel`` -- the tree's Q
stayed zero for a reason that had nothing to do with any configuration.

This module is that join, and it is deliberately a *loader*, not a
calculator.  The panel is the artifact the factor stage already wrote and
checksummed; re-evaluating the expression here would produce a second number
that could drift from the gated one, and a candidate would then be scored on a
factor that was never accepted.

Two sources, in order:

1. the registry row for the name, whose ``artifact_path`` is the authoritative
   location -- the factor stage wrote it and recorded its checksum;
2. the artifact directory by sanitised name, for a name the registry does not
   hold (a sidecar restored from a run whose registry was rebuilt, or a declared
   name that was written as an artifact by an earlier stage).

A miss is reported with everything needed to tell the two apart: the name, the
paths tried, and whether the registry knows the name at all.  "No panel" is the
normal state of a freshly proposed factor that has not been evaluated yet, so the
message has to distinguish it from a wiring fault rather than reading as one.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

#: Characters the artifact writer replaces in a factor name, and the same rule
#: applied here so a name maps to the file the writer produced.  Duplicated from
#: ``factor_eval`` on purpose: that module writes the file, this one reads it, and
#: a shared helper would let a change on the writing side silently move the
#: reading side with it -- which is the failure this constant exists to make
#: visible.
_SAFE_CHARACTERS = "._-"
_SAFE_NAME_LIMIT = 64


def artifact_name_for(factor_name: str) -> str:
    """The artifact file stem the factor-side writer uses for ``factor_name``."""

    safe = "".join(
        character if character.isalnum() or character in _SAFE_CHARACTERS else "_"
        for character in str(factor_name)
    )[: _SAFE_NAME_LIMIT]
    return safe or "factor"


class MissingPanelError(LookupError):
    """A factor name the local evaluation path cannot turn into a panel.

    A distinct type rather than a bare ``ValueError`` so a caller can report it
    as a wiring gap with the paths it tried, which is what the previous
    one-line message could not carry.
    """


@dataclass(frozen=True)
class PanelLoad:
    """One loaded factor: its panel, and where it came from."""

    name: str
    panel: pd.DataFrame
    direction: int
    source: str
    artifact_path: str


class FactorPanelSource:
    """Load a selected factor's panel from its artifact, once per name.

    ``registry`` is optional.  Without one, only the artifact directory is
    searched, which is the right behaviour for a caller that has the artifacts
    and no database -- and is stated in the failure message rather than guessed
    at.
    """

    def __init__(
        self,
        *,
        artifact_dir: str | Path,
        registry: Any | None = None,
        rebalance_index: pd.DatetimeIndex | None = None,
    ) -> None:
        self.artifact_dir = Path(artifact_dir)
        self.registry = registry
        # The strategy pipeline reads a factor on the decision calendar, not on
        # every date the factor has a value for.  Reindexing here rather than at
        # the registration call means the loaded panel and the panel the
        # evaluator ranks are the same object, so a test can compare them.
        self.rebalance_index = rebalance_index
        self._loaded: dict[str, PanelLoad] = {}

    # ---- reading -----------------------------------------------------------

    def available_names(self) -> list[str]:
        """Registry names carrying a frozen artifact, alphabetically."""

        if self.registry is None:
            return []
        records = self.registry.list(status="accepted")
        return sorted({str(record.name) for record in records if record.artifact_path})

    def load(self, name: str) -> PanelLoad:
        """The panel for ``name``, or raise :class:`MissingPanelError`.

        Raises rather than returning ``None``: a caller that asked for a panel
        and got nothing has to decide what to do about it, and the two decisions
        (a proposal that was never evaluated, versus a path that is wrong) differ
        enough that the loader must say which one it is.
        """

        cached = self._loaded.get(name)
        if cached is not None:
            return cached

        record = None
        if self.registry is not None:
            try:
                record = self.registry.get_by_name(name)
            except Exception as error:  # a registry that cannot answer is not a miss
                warnings.warn(
                    f"factor registry lookup failed for {name!r}: {type(error).__name__}: {error}",
                    stacklevel=2,
                )

        candidates: list[Path] = []
        if record is not None and record.artifact_path:
            candidates.append(Path(record.artifact_path))
        candidates.append(self.artifact_dir / f"{artifact_name_for(name)}.parquet")

        for path in candidates:
            if not path.is_file():
                continue
            frame = pd.read_parquet(path, engine="pyarrow")
            panel = self._orient(frame)
            loaded = PanelLoad(
                name=name,
                panel=panel,
                direction=_direction_of(record),
                source=("registry_artifact" if record is not None and record.artifact_path else "artifact_directory"),
                artifact_path=str(path),
            )
            self._loaded[name] = loaded
            return loaded

        known = None if record is None else str(record.status)
        raise MissingPanelError(
            f"no factor panel for {name!r}: tried "
            + ", ".join(str(path) for path in candidates)
            + (
                f"; the registry has no row for that name"
                if record is None
                else f"; the registry row is status={known!r} with artifact_path={record.artifact_path!r}"
            )
            + ". A factor enters the local strategy path only after the factor stage "
            "accepted it and wrote its artifact."
        )

    def _orient(self, frame: pd.DataFrame) -> pd.DataFrame:
        """The panel on the decision calendar, in the strategy layer's orientation.

        The artifact is written as ``index=dt`` / ``columns=symbol`` by the factor
        evaluator, which is already the orientation the backtest consumes, so the
        only transformation is the calendar restriction.  Two degenerate cases are
        errors rather than empty panels: a panel whose dates do not intersect the
        decision calendar at all, and one that intersects but carries no value
        anywhere on it.  Both would otherwise register silently, and every
        candidate using them would then fail on a gate layer's zero survivors --
        which reads as a factor problem rather than as a misaligned artifact.

        A panel that is partly ``NaN`` is not an error: a rolling factor has no
        value over its own warm-up, and the rank pipeline already treats a missing
        value as "not selectable today".
        """

        panel = frame.copy()
        panel.index = pd.to_datetime(panel.index)
        panel = panel.sort_index()
        if self.rebalance_index is None:
            return panel.astype(float)
        # Intersection, not ``reindex(...).empty``: reindexing onto a non-empty
        # calendar always yields rows, so an emptiness test there can never tell
        # "no shared date" from "shared dates with no value" -- the two need
        # different messages, because one is a wrong artifact and the other is a
        # wrong calendar.
        shared = panel.index.intersection(self.rebalance_index)
        if len(shared) == 0:
            raise MissingPanelError(
                f"factor panel covers {panel.index.min()}..{panel.index.max()}, which does not "
                f"intersect the decision calendar {self.rebalance_index.min()}..{self.rebalance_index.max()}"
            )
        # The dates are a *check*, not a slice.  The panel keeps every date the
        # factor stage wrote, including the warm-up before the window opens, and
        # the evaluator samples it on the candidate's own cadence.  Slicing here
        # onto one cadence would have made a weekly strategy and a monthly one
        # read two different panels for the same factor.
        if not panel.reindex(self.rebalance_index).notna().to_numpy().any():
            raise MissingPanelError(
                f"factor panel and the decision calendar share {len(shared)} date(s) "
                f"({shared.min()}..{shared.max()}), but the panel carries no value on any of them; "
                f"the artifact cannot be ranked on this calendar"
            )
        return panel.astype(float)


def _direction_of(record: Any) -> int:
    """A factor's frozen orientation, read from the factor stage's own metrics.

    The sign of the recorded aggregate RankIC is the factor stage's verdict on
    which way the factor predicts; it is not re-derived from the strategy side's
    data, which would let the search flip a factor to improve its own Q.  A
    record with no usable RankIC defaults to ``+1``, matching the snapshot
    builder's rule, so one convention covers both readers.
    """

    if record is None:
        return 1
    from rdagent.scenarios.gf_quant.strategy.snapshot import _factor_direction

    metrics = record.metrics if isinstance(record.metrics, dict) else {}
    return _factor_direction(metrics)
