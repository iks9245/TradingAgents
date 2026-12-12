"""Verified figures for the agents downstream of the analysts.

The analysts have had deterministic snapshots for a while: the market analyst
is handed verified OHLCV and indicators, the fundamentals analyst is handed
recomputed margins and ratios with their operands printed. Everything after
them read prose only.

That gap is what makes a wrong figure unrecoverable once it is written down.
The Bull and Bear researchers receive the same four report fields and neither
has a route back to the source, so a bad number arrives as a *shared premise*:
the bull argues from it, the bear argues against the conclusion rather than the
number, and the adversarial structure never touches it. Adversarial agents can
contest interpretations of a fact; they cannot contest the fact itself when
both sides were handed it and neither can look it up.

The Portfolio Manager is the sharpest case, because it sets a price target
while seeing only the debate. It was already given verified price levels after
inventing valuation arithmetic to justify one ("$450 implies about 40x 2025 PE"
when FY EPS made it 170x) — but price levels alone cannot check a P/E. The EPS
that would have caught it lives in the fundamentals snapshot, which nothing
downstream of the analysts could see.

This module resolves both snapshots once at run start, stores them on the
state, and hands them to the debate and decision agents with one rule attached:
where a report disagrees with the block, the block stands and the conflict gets
named. That gives at least one party in the debate something to check a premise
against, which is the only place in the pipeline where a premise can still be
challenged.
"""

from __future__ import annotations

import contextlib
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from math import isfinite
from typing import Any

from tradingagents.dataflows.fundamentals_validator import (
    render_fundamentals_snapshot_block,
    resolve_fundamentals_snapshot,
)
from tradingagents.dataflows.market_data_validator import (
    get_trade_reference_levels,
    parse_trade_reference_block,
    render_trade_reference_block,
)
from tradingagents.report_lint import SeriesPoint

# Kept separate from the block itself so the rule is identical for every
# consumer. The last sentence is the point of the whole mechanism: a debater
# who spots a bad premise is the only actor positioned to catch it, because
# every check after this point runs on prose that already contains it.
VERIFIED_EVIDENCE_RULE = """
**Using the verified figures.** The block(s) above were computed in Python from
the same price data and filings the analysts worked from, before any agent wrote
prose. They are not a summary of the reports — they are the source the reports
were supposed to draw from.

Where an analyst report, a debate turn, a news item, or a social post states a
figure that disagrees with a verified block, **the verified figure stands**. Name
the conflict explicitly — which source said what, and what the verified value is
— rather than averaging the two, silently preferring one, or reconciling them
into a third number. Quote a verified figure with the period or as-of date it
carries; a value labelled (TTM) or (MRQ) is not a fiscal-year figure.

Challenging a figure on this basis is not a digression from your argument. Every
check downstream of you runs on prose that already contains the error, so this is
the last point at which a wrong premise can be caught.
""".strip()

_MARKET_UNAVAILABLE = render_trade_reference_block(None, include_proposal_rule=False)

# Sourced from the fundamentals validator's own notice so the wording an agent
# sees is identical whether the lookup failed or was never made.
FUNDAMENTALS_UNAVAILABLE = render_fundamentals_snapshot_block("", "")


@dataclass(frozen=True)
class VerifiedEvidence:
    """What one run resolved once, for every consumer that needs it.

    A record rather than a tuple because the figures arrived after the blocks
    did and the series arrived after the figures, and widening a tuple breaks
    every unpacking call site each time it happens.

    ``series`` is held in the JSON shape it travels in on the state, because
    LangGraph checkpoints the state; ``verified_series_from_state`` is where it
    becomes typed again.
    """

    market: str = _MARKET_UNAVAILABLE
    fundamentals: str = FUNDAMENTALS_UNAVAILABLE
    figures: dict[str, float] = field(default_factory=dict)
    series: dict[str, list[dict]] = field(default_factory=dict)


def resolve_verified_evidence(
    ticker: str, trade_date: str, asset_type: str = "stock"
) -> VerifiedEvidence:
    """Resolve the verified blocks, and the figures behind them, for a run.

    Called once per run from the entry point — ``propagate()`` or the CLI — not
    from inside the graph. Both underlying resolvers fail open, returning an
    explicit "unavailable" notice rather than raising, so a missing vendor
    response degrades the prompt instead of blocking the run. Crypto is the
    ordinary case for missing fundamentals, not an error.

    ``figures`` is what the blocks were computed from, kept so the report linter
    can adjudicate against the source instead of only against the report. An
    unavailable block contributes none: the linter then falls back to the
    weaker check that has always worked on the report's own text.
    """
    if not ticker or not trade_date:
        return VerifiedEvidence()

    levels = get_trade_reference_levels(ticker, str(trade_date))
    market_block = render_trade_reference_block(levels, include_proposal_rule=False)

    # Crypto has no filings to verify against. Asking anyway returns the
    # unavailable notice, which is the right text to show — but skipping the
    # lookup avoids a pointless vendor round-trip on every crypto run.
    if asset_type == "crypto":
        return VerifiedEvidence(market_block, FUNDAMENTALS_UNAVAILABLE)

    snapshot = resolve_fundamentals_snapshot(ticker, str(trade_date))
    return VerifiedEvidence(
        market_block,
        snapshot.block,
        snapshot.facts.verified_figures(),
        series={
            metric: [asdict(point) for point in points]
            for metric, points in snapshot.facts.verified_series().items()
        },
    )


def get_verified_evidence_block(
    state: Mapping[str, Any], *, include_market: bool = True
) -> str:
    """Return the verified-evidence section for a downstream agent's prompt.

    Reads the blocks resolved once at run start and stored on the state (see
    ``TradingAgentsGraph.resolve_verified_evidence``). A state built without
    them — bare programmatic states, tests — degrades to the explicit
    "unavailable" notices rather than resolving here, following the same rule
    ``get_instrument_context_from_state`` states for the instrument context: a
    consumer must never be forced into a vendor lookup mid-graph. The
    degradation is visible in the prompt, so an agent told the figures are
    unavailable declines to state them instead of quietly inventing them.

    ``include_market=False`` is for the Trader and the Portfolio Manager, which
    already render their own price-levels block carrying the execution rule
    about ATR distances; repeating the levels would put the same numbers in one
    prompt twice under two different headings.
    """
    market = state.get("verified_market_block")
    fundamentals = state.get("verified_fundamentals_block")

    if not _is_present(market):
        market = _MARKET_UNAVAILABLE
    if not _is_present(fundamentals):
        fundamentals = FUNDAMENTALS_UNAVAILABLE

    sections = []
    if include_market:
        sections.append("<start_of_verified_market_data>\n" + market.strip() + "\n<end_of_verified_market_data>")
    sections.append(
        "<start_of_verified_fundamentals>\n"
        + fundamentals.strip()
        + "\n<end_of_verified_fundamentals>"
    )
    sections.append(VERIFIED_EVIDENCE_RULE)
    return "\n\n".join(sections)


def verified_figures_from_state(state: Mapping[str, Any]) -> dict[str, float]:
    """The run's settled figures, keyed by the metric names ``report_lint`` uses.

    The report linter is the last gate, and until now the only reference it had
    for "is this number right" was the rest of the report. The same blocks that
    let the debate check a premise let the linter adjudicate one — the state
    already carries them, so this is a read rather than a lookup, which matters
    because linting happens while a finished report is being written.

    The market levels are read back out of their own rendered block, which is
    exact because one shared table drives the renderer and the parser. The
    fundamentals figures are *not* parsed back: that block is prose and tables
    shaped by whichever statements a vendor returned, so guessing figures out of
    it would put invented authority behind a warning. They ride on the state as
    the record they were computed as, and a run whose entry point did not
    resolve them simply contributes none.
    """
    figures: dict[str, float] = {}

    market = state.get("verified_market_block")
    if _is_present(market):
        # No figure is better than a wrong one: an unparseable block leaves the
        # linter on the report's own text rather than on a misread level.
        with contextlib.suppress(Exception):
            figures.update(parse_trade_reference_block(market))

    fundamentals = state.get("verified_fundamentals_figures")
    if isinstance(fundamentals, Mapping):
        figures.update(
            {
                metric: float(value)
                for metric, value in fundamentals.items()
                if isinstance(value, (int, float)) and not isinstance(value, bool)
            }
        )
    return figures


def verified_series_from_state(state: Mapping[str, Any]) -> dict[str, tuple[SeriesPoint, ...]]:
    """The run's per-period cash-flow amounts, keyed by ``report_lint`` metric.

    Rebuilt from the JSON shape the state carries them in. An entry that is not
    exactly a period, a known basis, and a finite number is dropped rather than
    coerced: a point the linter adjudicates against must be one the snapshot
    actually computed, and a coerced one would put invented authority behind a
    warning. A metric left with no valid points contributes none, so the linter
    falls back to the self-consistency check for it.
    """
    series: dict[str, tuple[SeriesPoint, ...]] = {}
    with contextlib.suppress(Exception):
        payload = state.get("verified_fundamentals_series")
        if not isinstance(payload, Mapping):
            return series
        for metric, entries in payload.items():
            if not isinstance(metric, str) or not isinstance(entries, (list, tuple)):
                continue
            points = []
            for entry in entries:
                if not isinstance(entry, Mapping):
                    continue
                with contextlib.suppress(OverflowError):
                    period = entry.get("period")
                    basis = entry.get("basis")
                    value = entry.get("value")
                    if (
                        isinstance(period, str)
                        and isinstance(basis, str)
                        and basis in {"quarter", "annual"}
                        and isinstance(value, (int, float))
                        and not isinstance(value, bool)
                        and isfinite(value)
                    ):
                        points.append(SeriesPoint(period, basis, value))
            if points:
                series[metric] = tuple(points)
    return series


def _is_present(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())
