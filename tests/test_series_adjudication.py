"""The report linter can name a swapped cash-flow label using the run's snapshot."""

import json
import re
from dataclasses import asdict, fields

import pandas as pd
import pytest

from tests.test_fundamentals_validator import _ticker
from tests.test_report_lint import TestCrossLabelConfusion as CrossLabelFixtures
from tradingagents.agents.utils import verified_evidence
from tradingagents.agents.utils.verified_evidence import (
    VerifiedEvidence,
    resolve_verified_evidence,
    verified_series_from_state,
)
from tradingagents.dataflows import fundamentals_validator as validator
from tradingagents.dataflows.fundamentals_validator import (
    _SERIES_FACT_METRICS,
    FundamentalFacts,
)
from tradingagents.graph.propagation import Propagator
from tradingagents.report_lint import (
    _SERIES_ALIASES,
    SeriesPoint,
    _metric_values,
    _table_series_values,
    lint_report,
)
from tradingagents.reporting import write_report_tree

pytestmark = pytest.mark.unit

Q1 = "2026-03-31"
Q2 = "2026-06-30"
INTC_SERIES = {
    "ocf": (SeriesPoint(Q2, "quarter", 7.006e9), SeriesPoint(Q1, "quarter", 1.10e9)),
    "fcf": (SeriesPoint(Q2, "quarter", 4.45e9), SeriesPoint(Q1, "quarter", -2.54e9)),
}
SWAPPED_OCF = "Prior quarters showed OCF of -$2.54B"
SWAPPED_SUMMARY = (
    "OCF is stated as -2.54B, but that is the verified simplified FCF "
    "for the quarter ending 2026-03-31"
)
UNMARKED_TABLE = "| Period | OCF | FCF |\n|---|---|---|\n| Q1 | -2,540 | -2,540 |"


@pytest.fixture
def fake_ticker(monkeypatch):
    ticker = _ticker()
    monkeypatch.setattr(validator.yf, "Ticker", lambda symbol: ticker)
    monkeypatch.setattr(validator, "load_ohlcv", lambda symbol, date: pd.DataFrame())
    return ticker


@pytest.fixture
def serialized_series():
    return {metric: [asdict(point) for point in points] for metric, points in INTC_SERIES.items()}


def test_series_metric_table_links_the_snapshot_and_linter():
    """A misspelled field or metric would leave a retained series unread."""
    for metric, field_name in _SERIES_FACT_METRICS:
        assert field_name in {field.name for field in fields(FundamentalFacts)}
        assert metric in _SERIES_ALIASES


def test_retained_series_match_the_printed_periods_and_amounts(fake_ticker):
    """Compare the record with the renderer to catch drift in either direction."""
    old_quarter = pd.Timestamp("2023-12-31")
    fake_ticker.quarterly_cashflow[old_quarter] = [42e6, -2e6, 40e6]
    fake_ticker.cashflow[pd.Timestamp("2021-12-31")] = [42e6, -2e6, 40e6]
    # One period has only an OCF point, and another FCF differs from OCF minus capex.
    fake_ticker.quarterly_cashflow.loc["Free Cash Flow", pd.Timestamp("2024-03-31")] = float("nan")
    fake_ticker.quarterly_cashflow.loc["Free Cash Flow", pd.Timestamp("2024-12-31")] = 2.6e6
    snapshot = validator.build_verified_fundamentals("AMD", "2025-12-31")

    annual = snapshot.block.split("### Cash flow — annual", 1)[1].split("\n### ", 1)[0]
    annual_rows = re.findall(r"^\| (\d{4}-\d{2}-\d{2}) \| (\S+) \| \S+ \| (\S+) \|", annual, re.M)
    quarterly = snapshot.block.split("### Cash flow — labelled series", 1)[1].split("\n### ", 1)[0]
    quarter_rows = re.findall(
        r"^- (\d{4}-\d{2}-\d{2}): OCF (\S+) \| capex \S+ \| simplified FCF \(OCF - capex\) (\S+)$",
        quarterly,
        re.M,
    )
    assert len(annual_rows) == 4
    assert len(quarter_rows) == 5

    rendered = {"ocf": {}, "fcf": {}}
    for basis, rows in (("annual", annual_rows), ("quarter", quarter_rows)):
        for period, ocf, fcf in rows:
            for metric, value in (("ocf", ocf), ("fcf", fcf)):
                if value != "N/A":
                    rendered[metric][period, basis] = value
    series = snapshot.facts.verified_series()
    assert {
        metric: {(p.period, p.basis): f"{p.value / 1e6:,.0f}" for p in points}
        for metric, points in series.items()
    } == rendered
    assert SeriesPoint("2024-12-31", "quarter", 2.6e6) in series["fcf"]
    for points in series.values():
        dates = [point.period for point in points]
        assert dates == sorted(dates, reverse=True)


def test_missing_vendor_fcf_stays_missing(fake_ticker):
    """Even with both operands available, the snapshot prints N/A for missing FCF."""
    for statement in (fake_ticker.cashflow, fake_ticker.quarterly_cashflow):
        statement.drop(index="Free Cash Flow", inplace=True)
    snapshot = validator.build_verified_fundamentals("AMD", "2025-12-31")
    assert snapshot.facts.verified_series().keys() == {"ocf"}
    assert "simplified FCF (OCF - capex) N/A" in snapshot.block


def test_unavailable_snapshot_leaves_no_series(monkeypatch):
    """A vendor failure provides no period evidence to adjudicate against."""
    def unavailable(*args):
        raise RuntimeError("vendor unavailable")

    monkeypatch.setattr(validator, "build_verified_fundamentals", unavailable)
    monkeypatch.setattr(verified_evidence, "get_trade_reference_levels", lambda *_: None)
    snapshot = validator.resolve_fundamentals_snapshot("AMD", "2026-08-08")
    assert "UNAVAILABLE" in snapshot.block
    assert snapshot.facts.verified_series() == {}
    assert resolve_verified_evidence("AMD", "2026-08-08").series == {}


@pytest.mark.parametrize(("ticker", "asset_type"), [("BTC-USD", "crypto"), ("", "stock")])
def test_runs_without_a_fundamentals_lookup_have_no_series(monkeypatch, ticker, asset_type):
    """Neither crypto nor a missing ticker has statements to resolve."""
    def unexpected_lookup(*args):
        pytest.fail("fundamentals should not be fetched")

    monkeypatch.setattr(verified_evidence, "get_trade_reference_levels", lambda *_: None)
    monkeypatch.setattr(verified_evidence, "resolve_fundamentals_snapshot", unexpected_lookup)
    assert resolve_verified_evidence(ticker, "2026-08-08", asset_type).series == {}


@pytest.mark.parametrize(
    ("report", "metric", "amount"),
    [
        ("Operating cash flow of $7.01B", "ocf", 7.01e9),
        ("operating cash flow surged to **$7.01 billion**", "ocf", 7.01e9),
        ("- 2025 Operating Cash Flow: $9,697M", "ocf", 9.697e9),
        ("- 2025 Simplified FCF: -$4,949M", "fcf", -4.949e9),
        ("经营现金流70.06亿美元", "ocf", 7.006e9),
        ("自由现金流为44.5亿美元", "fcf", 4.45e9),
        ("| Operating Cash Flow | 7.01B USD |", "ocf", 7.01e9),
        ("OCF of -$2.54B", "ocf", -2.54e9),
        ("OCF 7.01 Bear", "ocf", None),
        ("OCF 7.01 bNonsense", "ocf", None),
        ("OCF 8.2%", "ocf", None),
        ("OCF 1.5x", "ocf", None),
        ("OCF 1.5 倍", "ocf", None),
    ],
)
def test_currency_magnitude_in_report_phrasings(report, metric, amount):
    """The units must come from the number's own suffix and preserve its sign."""
    reading, = _metric_values(report, _SERIES_ALIASES)[metric]
    if amount is None:
        assert reading.magnitude is None
    else:
        assert reading.value * reading.magnitude == pytest.approx(amount)


@pytest.mark.parametrize(
    ("unit", "magnitude"),
    [
        ("bn", 1e9), ("BILLION", 1e9), ("十億", 1e9), ("十亿", 1e9),
        ("mn", 1e6), ("MM", 1e6), ("MiLLion", 1e6), ("百萬", 1e6), ("百万", 1e6),
        ("K", 1e3), ("thousand", 1e3), ("億", 1e8), ("亿", 1e8),
        ("萬", 1e4), ("万", 1e4),
    ],
)
def test_currency_suffixes_in_table_columns(unit, magnitude):
    """A column reading carries the same scales and spelling as a prose reading."""
    report = f"| Period | OCF |\n|---|---|\n| Q1 | 2 {unit} |"
    reading, = _table_series_values(report)["ocf"]
    assert reading.magnitude == magnitude
    assert reading.suffix == f" {unit}"


def test_intc_single_swapped_label_names_the_verified_values():
    """One bad label is actionable even when the report never names the other one."""
    finding, = lint_report(SWAPPED_OCF, verified_series=INTC_SERIES)
    assert finding.kind == "contradiction"
    assert finding.summary == SWAPPED_SUMMARY
    assert finding.detail == (
        "Verified simplified FCF, quarter ending 2026-03-31: -2,540M. "
        "Verified operating cash flow for that quarter: 1,100M. "
        "Operating and free cash flow differ by capital expenditure."
    )


@pytest.mark.parametrize(
    ("report", "metric"),
    [
        ("FCF was $4.45B in Q2 2026", "fcf"),
        ("operating cash flow of $7.01B", "ocf"),
        ("经营现金流70.06亿美元", "ocf"),
        ("FCF (TTM) 4.87B", "fcf"),
        ("OCF of -2,540", "ocf"),
        ("OCF of $2.54B", "ocf"),
        ("OCF of 0B", "ocf"),
    ],
)
def test_cash_flow_readings_without_a_positive_swap_stay_quiet(report, metric):
    """Faithfulness, ambiguity, and absent amounts are all grounds for silence."""
    assert _metric_values(report, _SERIES_ALIASES)[metric]
    assert lint_report(report, verified_series=INTC_SERIES) == []


@pytest.mark.parametrize("report", ["FCF of about $7B", "FCF was approximately $7.01B"])
def test_a_hedged_cash_flow_figure_is_never_adjudicated(report):
    """A writer saying the figure is rounded is not making a claim to identify."""
    assert lint_report(report, verified_series=INTC_SERIES) == []


def test_crosslabel_falls_back_only_for_unresolved_pairs():
    """The old finding adds no information when the snapshot resolves either side."""
    marked = f"{SWAPPED_OCF}\nFCF was -2.54B."
    assert [f.kind for f in lint_report(marked)] == ["crosslabel"]
    assert [f.kind for f in lint_report(marked, verified_series=INTC_SERIES)] == ["contradiction"]
    assert [f.kind for f in lint_report(marked, verified_series={"fcf": INTC_SERIES["fcf"]})] == [
        "crosslabel"
    ]
    old = lint_report(UNMARKED_TABLE)
    assert [f.kind for f in old] == ["crosslabel"]
    assert lint_report(UNMARKED_TABLE, verified_series=INTC_SERIES) == old
    unmatched = "OCF 4.87B. FCF 4.87B."
    assert lint_report(unmatched, verified_series=INTC_SERIES) == lint_report(unmatched)
    assert lint_report("OCF 7.01B. FCF 7.01.", verified_series=INTC_SERIES) == []


def test_a_verified_own_point_has_priority_over_another_labels_point():
    """Even an exact match of the other metric cannot discredit a faithful reading."""
    series = {**INTC_SERIES, "fcf": (SeriesPoint(Q1, "quarter", 7.01e9),)}
    report = "OCF was 7.01B. FCF was 7.01B."
    assert [f.kind for f in lint_report(report)] == ["crosslabel"]
    assert lint_report(report, verified_series=series) == []


def test_swaps_are_symmetric_and_deduplicated_across_prose_and_tables():
    """One point can be copied repeatedly or use another currency suffix."""
    report = "FCF was 1,100M. FCF of 1.10B.\n| Period | FCF |\n|---|---|\n| Q1 | 1.10B |"
    finding, = lint_report(report, verified_series=INTC_SERIES)
    assert finding.kind == "contradiction"
    assert finding.summary == (
        "FCF is stated as 1,100M, but that is the verified operating cash flow "
        "for the quarter ending 2026-03-31"
    )
    assert "Verified simplified FCF for that quarter: -2,540M." in finding.detail


def test_table_column_can_identify_a_swap_but_not_an_approximation():
    """Column labels supply provenance even when the row carries no metric names."""
    report = "| Period | OCF |\n|---|---|\n| Q1 | -$2.54B |"
    finding, = lint_report(report, verified_series=INTC_SERIES)
    assert finding.summary == SWAPPED_SUMMARY
    approximate = report.replace("-$2.54B", "about -$2.54B")
    assert lint_report(approximate, verified_series=INTC_SERIES) == []


@pytest.mark.parametrize(
    ("points", "period_phrase"),
    [
        ((SeriesPoint(Q2, "quarter", -2.55e9), SeriesPoint("2025-12-31", "annual", -2.54e9)),
         "fiscal year ending 2025-12-31"),
        ((SeriesPoint(Q1, "quarter", -2.54e9), SeriesPoint(Q2, "quarter", -2.54e9)),
         "quarter ending 2026-06-30"),
        ((SeriesPoint(Q1, "annual", -2.54e9), SeriesPoint(Q1, "quarter", -2.54e9)),
         "quarter ending 2026-03-31"),
    ],
)
def test_series_match_prefers_distance_then_date_then_quarter(points, period_phrase):
    """Choice of evidence must be reproducible regardless of point ordering."""
    series = {"ocf": (SeriesPoint("2025-06-30", "quarter", 1.1e9),), "fcf": points}
    finding, = lint_report(SWAPPED_OCF, verified_series=series)
    assert finding.summary.endswith(period_phrase)
    assert "No verified operating cash flow figure exists for that " in finding.detail


@pytest.mark.parametrize(
    ("reading", "amount", "expected"),
    [("OCF 8M", 8.09e6, True), ("OCF 7.010B", 7.006e9, True), ("OCF 7.010B", 6.97e9, False)],
)
def test_series_match_uses_both_last_place_and_relative_tolerance(reading, amount, expected):
    """Either tolerance may identify a point, but a wider relative drift cannot."""
    series = {**INTC_SERIES, "ocf": (SeriesPoint(Q1, "quarter", 1.1e9),),
              "fcf": (SeriesPoint(Q1, "quarter", amount),)}
    assert bool(lint_report(reading, verified_series=series)) is expected


@pytest.mark.parametrize("series", [None, {}, "malformed"])
@pytest.mark.parametrize(
    "report",
    [
        CrossLabelFixtures.REPORT,
        CrossLabelFixtures.REPORT.replace(
            "OCF of -$2.54B and $1.10B", "OCF of $1.10B and FCF of -$2.54B"
        ),
        "營業利潤率 14.4%  (36.94 / 346.39)",
        "債務權益比 6.01%\n債務權益比 6.01 倍",
        "50日SMA 514.33\n50 日均價 512.95",
        "ATR 40.39\nstop at 1.5x ATR",
    ],
)
def test_existing_lint_reports_have_the_same_findings_without_series(report, series):
    """Older and malformed checkpoints leave the original report checks in place."""
    assert lint_report(report, verified_series=series) == lint_report(report)


def test_series_only_phrasings_do_not_expand_the_legacy_crosslabel_check():
    """Accepting new wording for adjudication must preserve the historical output."""
    report = "operating cash flow surged to **$4.45 billion**. FCF 4.45B."
    assert lint_report(report) == []
    finding, = lint_report(report, verified_series=INTC_SERIES)
    assert "4.45 billion" in finding.summary


@pytest.mark.parametrize("payload", [None, "no points", [], {"ocf": None}, {"fcf": {}}])
def test_malformed_checkpoint_payloads_are_ignored(payload):
    """An older checkpoint or an invalid container must leave the linter usable."""
    assert verified_series_from_state({"verified_fundamentals_series": payload}) == {}
    assert verified_series_from_state({}) == {}


@pytest.mark.parametrize(
    "entry",
    [
        None, "no point", {}, {"basis": "quarter", "value": 1},
        {"period": Q1, "value": 1}, {"period": Q1, "basis": "quarter"},
        {"period": 20260331, "basis": "quarter", "value": 1},
        {"period": Q1, "basis": "monthly", "value": 1},
        {"period": Q1, "basis": [], "value": 1},
        *(
            {"period": Q1, "basis": "quarter", "value": value}
            for value in ("1.0", True, float("nan"), float("inf"), float("-inf"), 10**400)
        ),
    ],
)
def test_bad_checkpoint_points_do_not_hide_valid_siblings(entry):
    """One damaged entry should neither be coerced nor erase the rest of the series."""
    good = {"period": Q1, "basis": "annual", "value": 12}
    state = {"verified_fundamentals_series": {"ocf": [entry, good], "fcf": [entry]}}
    assert verified_series_from_state(state) == {"ocf": (SeriesPoint(Q1, "annual", 12),)}


def test_series_survives_initial_state_and_json_round_trip(serialized_series):
    """The graph must checkpoint plain data and reconstruct exactly the same points."""
    state = Propagator().create_initial_state(
        "INTC", "2026-08-06", verified_fundamentals_series=serialized_series
    )
    assert state["verified_fundamentals_series"] == serialized_series
    assert state["verified_fundamentals_series"] is not serialized_series
    assert verified_series_from_state(json.loads(json.dumps(state, allow_nan=False))) == INTC_SERIES


def test_evidence_resolves_series_from_the_same_snapshot(monkeypatch, serialized_series):
    """The state carries actual snapshot points without parsing the prompt block."""
    snapshot = validator.FundamentalsSnapshot("block", FundamentalFacts(**INTC_SERIES))
    monkeypatch.setattr(verified_evidence, "resolve_fundamentals_snapshot", lambda *_: snapshot)
    monkeypatch.setattr(verified_evidence, "get_trade_reference_levels", lambda *_: None)
    assert resolve_verified_evidence("INTC", "2026-08-06").series == serialized_series
    assert VerifiedEvidence().series == {}


def test_saved_report_warns_using_checkpointed_series(tmp_path, monkeypatch, serialized_series):
    """Cash-flow adjudication must reach the written warning even if scalars fail."""
    def unreadable(*args):
        raise ValueError("scalar evidence unreadable")

    monkeypatch.setattr(verified_evidence, "verified_figures_from_state", unreadable)
    state = {
        "fundamentals_report": SWAPPED_OCF,
        "verified_fundamentals_series": serialized_series,
    }
    complete = write_report_tree(state, "INTC", tmp_path)
    warnings = (tmp_path / "numeric_warnings.md").read_text(encoding="utf-8")
    assert f"[contradiction] {SWAPPED_SUMMARY}" in warnings
    assert warnings in complete.read_text(encoding="utf-8")
