"""Historical runs only get data available at their requested cutoff."""

import json
from collections import Counter
from datetime import date, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import Mock, call

import pandas as pd
import pytest

from tradingagents.agents.analysts import sentiment_analyst
from tradingagents.agents.utils import fundamental_data_tools, prediction_markets_tools
from tradingagents.backtest.grid import EvalPoint
from tradingagents.backtest.harness import DATA_RULES_VERSION, DecisionCache
from tradingagents.dataflows import (
    alpha_vantage_fundamentals as av,
    fred,
    fundamentals_validator as validator,
    interface,
    market_data_validator,
    point_in_time,
    polymarket,
    y_finance,
)
from tradingagents.dataflows.errors import NoMarketDataError
from tradingagents.report_lint import SeriesPoint

pytestmark = pytest.mark.unit

Q1 = "2026-03-31"
Q2 = "2026-06-30"


@pytest.fixture
def freeze_today(monkeypatch):
    def freeze(day):
        class FrozenDate(date):
            @classmethod
            def today(cls):
                return cls.fromisoformat(day)

        monkeypatch.setattr(point_in_time, "date", FrozenDate)

    freeze("2026-12-12")
    return freeze


@pytest.mark.parametrize(("curr_date", "historical"), [
    ("2026-12-07", False), ("2026-12-06", True), ("2026-12-13", False),
    ("2026-12-12", False), (None, False), ("", False),
])
def test_live_window(freeze_today, curr_date, historical):
    assert point_in_time.is_historical(curr_date) is historical


def test_malformed_analysis_date_raises(freeze_today):
    with pytest.raises(ValueError):
        point_in_time.is_historical("invalid date")


@pytest.mark.parametrize(("symbol", "us_listed", "annual", "lag"), [
    ("BRK-B", True, False, 50), ("BRK-B", True, True, 90),
    ("0700.HK", False, False, 90), ("0700.HK", False, True, 120),
])
def test_publication_boundary(symbol, us_listed, annual, lag):
    assert point_in_time.is_us_listed(symbol) is us_listed
    period = date(2026, 6, 30)
    last_hidden = (period + timedelta(days=lag - 1)).isoformat()
    first_visible = (period + timedelta(days=lag)).isoformat()
    assert not point_in_time.is_published(period, last_hidden, annual=annual, us_listed=us_listed)
    assert point_in_time.is_published(period, first_visible, annual=annual, us_listed=us_listed)


def _frame(rows, *periods):
    return pd.DataFrame(rows, index=pd.to_datetime(list(periods))).T


class _RecordingTicker:
    def __init__(self, **attributes):
        self.attributes = attributes
        self.reads = Counter()

    def __getattr__(self, name):
        self.reads[name] += 1
        value = self.attributes[name]
        if isinstance(value, Exception):
            raise value
        return value


@pytest.mark.parametrize(("tool", "statement"), [
    (y_finance.get_balance_sheet, "balance_sheet"),
    (y_finance.get_cashflow, "cashflow"),
    (y_finance.get_income_statement, "income_stmt"),
])
def test_intel_june_quarter_through_yahoo_tools(monkeypatch, freeze_today, tool, statement):
    quarterly = f"quarterly_{statement}"
    fake = _RecordingTicker(**{
        quarterly: _frame({"Line item": [222, 111, 999]}, Q2, Q1, "2026-09-30"),
        statement: _frame({"Line item": [333]}, "2026-12-31"),
    })
    ticker = Mock(return_value=fake)
    monkeypatch.setattr(y_finance.yf, "Ticker", ticker)

    hidden = tool("INTC", curr_date="2026-07-10")
    assert Q1 in hidden and Q2 not in hidden
    assert Q2 not in tool("INTC", curr_date="2026-08-18")
    assert Q2 in tool("INTC", curr_date="2026-08-19")
    assert ticker.call_args_list == [call("INTC")] * 3
    assert fake.reads == {quarterly: 3, statement: 3}

    freeze_today("2026-07-25")
    fake.reads.clear()
    live = tool("INTC", curr_date="2026-07-25")
    assert Q2 in live and Q1 in live and "2026-09-30" not in live
    assert fake.reads == {quarterly: 1}


@pytest.mark.parametrize(("symbol", "quarter_end", "first_visible"), [
    ("NVDA", "2026-01-31", "2026-05-01"),
    ("AAPL", "2026-09-30", "2026-12-29"),
])
def test_q4_and_annual_statement_share_the_annual_cutoff(
    monkeypatch, freeze_today, symbol, quarter_end, first_visible,
):
    freeze_today("2027-01-31")
    last_hidden = (date.fromisoformat(first_visible) - timedelta(days=1)).isoformat()
    frame = _frame({"Line item": [123]}, quarter_end)
    fake = _RecordingTicker(quarterly_income_stmt=frame, income_stmt=frame)
    monkeypatch.setattr(y_finance.yf, "Ticker", Mock(return_value=fake))
    for freq in ("quarterly", "annual"):
        with pytest.raises(NoMarketDataError, match="no income statement data"):
            y_finance.get_income_statement(symbol, freq, last_hidden)
        assert quarter_end in y_finance.get_income_statement(symbol, freq, first_visible)


@pytest.mark.parametrize("annual", [pd.DataFrame(), RuntimeError("unavailable")])
def test_missing_yahoo_year_end_uses_annual_lag(monkeypatch, freeze_today, annual):
    fake = _RecordingTicker(
        quarterly_cashflow=_frame({"Line item": [123]}, Q2), cashflow=annual,
    )
    monkeypatch.setattr(y_finance.yf, "Ticker", Mock(return_value=fake))
    with pytest.raises(NoMarketDataError, match="no cash flow data"):
        y_finance.get_cashflow("INTC", curr_date="2026-09-27")
    assert Q2 in y_finance.get_cashflow("INTC", curr_date="2026-09-28")


def _reports(*periods):
    return [{"fiscalDateEnding": period, "totalAssets": "10"} for period in periods]


def test_alpha_vantage_statement_cutoffs_use_unfiltered_annual_months(freeze_today):
    raw = json.dumps({
        "annualReports": _reports("2026-01-31"),
        "quarterlyReports": _reports("2026-01-31", "2025-10-31", "bad date", None) + [{}],
    })
    before = json.loads(av._filter_reports_by_date(raw, "2026-04-30", symbol="NVDA"))
    assert before == {"annualReports": [], "quarterlyReports": _reports("2025-10-31")}
    after = json.loads(av._filter_reports_by_date(raw, "2026-05-01", symbol="NVDA"))
    assert after == {"annualReports": _reports("2026-01-31"),
                     "quarterlyReports": _reports("2026-01-31", "2025-10-31")}
    earlier = json.dumps({"annualReports": _reports("2026-12-31"), "quarterlyReports": _reports(Q2)})
    for cutoff, expected in (("2026-07-10", []), ("2026-08-19", _reports(Q2))):
        parsed = json.loads(av._filter_reports_by_date(earlier, cutoff, symbol="INTC"))
        assert parsed == {"annualReports": [], "quarterlyReports": expected}
    freeze_today("2026-07-25")
    live = json.loads(av._filter_reports_by_date(earlier, "2026-07-25", symbol="INTC"))
    assert live == {"annualReports": [], "quarterlyReports": _reports(Q2)}


def test_alpha_vantage_unknown_year_end_and_exchange_lag(freeze_today):
    raw = json.dumps({"annualReports": _reports("invalid"), "quarterlyReports": _reports(Q2)})
    before = json.loads(av._filter_reports_by_date(raw, "2026-10-27", symbol="0700.HK"))
    assert before == {"annualReports": [], "quarterlyReports": []}
    after = json.loads(av._filter_reports_by_date(raw, "2026-10-28", symbol="0700.HK"))
    assert after == {"annualReports": [], "quarterlyReports": _reports(Q2)}


def test_historical_alpha_vantage_statement_rejects_unfilterable_body(monkeypatch, freeze_today):
    monkeypatch.setattr(av, "_make_api_request", Mock(return_value="unfilterable response"))
    with pytest.raises(NoMarketDataError, match="no filterable statement payload"):
        av.get_cashflow("INTC", curr_date="2026-07-10")


def test_snapshot_uses_only_published_data_in_block_and_facts(monkeypatch, freeze_today):
    income = _frame({"Total Revenue": [200e6, 100e6], "Operating Income": [30e6, 20e6]}, Q2, Q1)
    balance = _frame({
        "Total Debt": [25e6, 5e6], "Stockholders Equity": [10e6, 10e6],
        "Current Assets": [4e6, 10e6], "Current Liabilities": [10e6, 5e6],
    }, Q2, Q1)
    cash = _frame({"Operating Cash Flow": [987e6, 10e6], "Free Cash Flow": [654e6, 5e6]}, Q2, Q1)
    raw_annual = _frame({"Line item": [999]}, "2026-12-31")
    fake = _RecordingTicker(
        income_stmt=raw_annual, balance_sheet=raw_annual, cashflow=raw_annual,
        quarterly_income_stmt=income, quarterly_balance_sheet=balance, quarterly_cashflow=cash,
        info={"financialCurrency": "USD", "operatingMargins": 0.7891},
    )
    monkeypatch.setattr(validator.yf, "Ticker", Mock(return_value=fake))
    monkeypatch.setattr(market_data_validator, "get_trade_reference_levels", lambda *_: None)

    snapshot = validator.build_verified_fundamentals("INTC", "2026-07-10", reference_price=15)
    assert Q1 in snapshot.block and Q2 not in snapshot.block
    assert "Vendor ratio cross-check" not in snapshot.block and "78.91%" not in snapshot.block
    assert snapshot.facts.verified_figures() == {"debt_to_equity": 0.5, "current_ratio": 2.0}
    assert snapshot.facts.verified_series() == {
        "ocf": (SeriesPoint(Q1, "quarter", 10e6),), "fcf": (SeriesPoint(Q1, "quarter", 5e6),),
    }
    assert fake.reads == dict.fromkeys(fake.attributes, 1)

    published = validator.build_verified_fundamentals("INTC", "2026-08-19", reference_price=15)
    assert Q2 in published.block
    assert published.facts.verified_figures() == {"debt_to_equity": 2.5, "current_ratio": 0.4}
    assert published.facts.verified_series()["fcf"][0] == SeriesPoint(Q2, "quarter", 654e6)

    freeze_today("2026-07-25")
    live = validator.build_verified_fundamentals("INTC", "2026-07-25", reference_price=15)
    assert "Vendor ratio cross-check" in live.block and "78.91%" in live.block


def test_snapshot_cache_expires_live_rules_when_the_date_becomes_historical(monkeypatch, freeze_today):
    freeze_today("2026-12-07")
    build = Mock(side_effect=[
        validator.FundamentalsSnapshot("live", validator.FundamentalFacts()),
        validator.FundamentalsSnapshot("historical", validator.FundamentalFacts()),
    ])
    monkeypatch.setattr(validator, "build_verified_fundamentals", build)
    resolve = validator.resolve_fundamentals_snapshot
    resolve.cache_clear()
    try:
        assert resolve("INTC", "2026-12-07").block == "live"
        freeze_today("2026-12-12")
        assert resolve("INTC", "2026-12-07").block == "live"
        freeze_today("2026-12-13")
        assert resolve("INTC", "2026-12-07").block == "historical"
        assert build.call_count == 2
    finally:
        resolve.cache_clear()


def test_yahoo_overview_withholds_metrics_and_preserves_live_rendering(monkeypatch, freeze_today):
    info = {
        "longName": "Intel Corporation", "sector": "Technology", "industry": "Semiconductors",
        "currency": "USD", "marketCap": 123e9, "trailingPE": 13.37, "operatingMargins": 0.4267,
    }
    monkeypatch.setattr(y_finance.yf, "Ticker", Mock(return_value=SimpleNamespace(info=info)))

    class FrozenDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, 12, 12, 34, 56, tzinfo=tz)

    monkeypatch.setattr(y_finance, "datetime", FrozenDatetime)
    header = "# Company Fundamentals for INTC\n"
    retrieved = "# Data retrieved on: 2026-12-12 12:34:56\n"
    identity = "Name: Intel Corporation\nSector: Technology\nIndustry: Semiconductors\nQuote currency: USD\n"
    historical = y_finance.get_fundamentals("INTC", "2024-05-05")
    assert historical.startswith(header + identity)
    for forbidden in ("Market Cap", "PE Ratio", "Operating Margin", "123.00B", "13.37", "42.67%"):
        assert forbidden not in historical
    assert "after 2024-05-05" in historical and "verified fundamentals snapshot" in historical
    assert "Do not estimate withheld values" in historical
    assert y_finance.get_fundamentals("INTC", "2026-12-07") == (
        header + retrieved + y_finance._FUNDAMENTALS_PREAMBLE + "\n" + identity
        + "Market Cap: 123.00B USD  (exact: 123,000,000,000)\n"
        "PE Ratio (TTM, GAAP diluted): 13.37x  [unit: multiple]\n"
        "Operating Margin (vendor ratio): 42.67%  [unit: percent, raw 0.4267 from `operatingMargins`]"
    )


def test_yahoo_overview_preserves_no_data_error_and_withholds_valid_numeric_only_data(monkeypatch, freeze_today):
    info = {"trailingPegRatio": None}
    monkeypatch.setattr(y_finance.yf, "Ticker", Mock(return_value=SimpleNamespace(info=info)))
    with pytest.raises(NoMarketDataError):
        y_finance.get_fundamentals("INTC", "2024-05-05")
    info["marketCap"] = 123e9
    assert "overview fields were withheld" in y_finance.get_fundamentals("INTC", "2024-05-05")


def test_alpha_vantage_overview_withholds_metrics_and_keeps_live_bytes(monkeypatch, freeze_today):
    identity = {
        "Symbol": "INTC", "AssetType": "Common Stock", "Name": "Intel Corporation", "Exchange": "NASDAQ",
        "Currency": "USD", "Country": "USA", "Sector": "Technology", "Industry": "Semiconductors",
        "FiscalYearEnd": "December",
    }
    raw = json.dumps({**identity, "Description": "Current description", "MarketCapitalization": "123000000000",
                      "PERatio": "13.37", "ProfitMargin": "0.4267"}, indent=2)
    monkeypatch.setattr(av, "_make_api_request", Mock(return_value=raw))
    overview = json.loads(av.get_fundamentals("INTC", "2024-05-05"))
    note = overview.pop("PointInTimeNote")
    assert overview == identity
    assert "after 2024-05-05" in note and "verified fundamentals snapshot" in note
    assert "Do not estimate withheld values" in note
    assert av.get_fundamentals("INTC", "2026-12-07") == raw


def test_historical_alpha_vantage_overview_rejects_non_json(monkeypatch, freeze_today):
    monkeypatch.setattr(av, "_make_api_request", Mock(return_value="market cap,123"))
    with pytest.raises(NoMarketDataError, match="no usable company overview"):
        av.get_fundamentals("INTC", "2024-05-05")
    assert av.get_fundamentals("INTC", "2026-12-12") == "market cap,123"


@pytest.mark.parametrize(("trade_date", "historical"), [("2026-12-06", True), ("2026-12-07", False)])
def test_sentiment_fetches_social_only_for_live_dates(monkeypatch, freeze_today, trade_date, historical):
    stocktwits = Mock(return_value="stocktwits-data")
    reddit = Mock(return_value="reddit-data")
    news = Mock(return_value="dated news")
    invoke = Mock(return_value="report")
    monkeypatch.setattr(sentiment_analyst, "fetch_stocktwits_messages", stocktwits)
    monkeypatch.setattr(sentiment_analyst, "fetch_reddit_posts", reddit)
    monkeypatch.setattr(sentiment_analyst.get_news, "func", news)
    monkeypatch.setattr(sentiment_analyst, "bind_structured", Mock())
    monkeypatch.setattr(sentiment_analyst, "invoke_structured_or_freetext", invoke)
    sentiment_analyst.create_sentiment_analyst(Mock())({
        "company_of_interest": "INTC", "trade_date": trade_date, "messages": [],
    })
    assert news.call_args.args[-1] == trade_date
    prompt = invoke.call_args.args[2][0].content
    assert "dated news" in prompt
    if historical:
        stocktwits.assert_not_called()
        reddit.assert_not_called()
        for source in ("stocktwits", "reddit"):
            assert f"<{source} unavailable: the feed only serves current posts" in prompt
            assert f"{source}-data" not in prompt
        assert "An unavailable source contributes no sentiment signal" in prompt
    else:
        stocktwits.assert_called_once_with("INTC", limit=30)
        reddit.assert_called_once_with("INTC")
        assert "stocktwits-data" in prompt and "reddit-data" in prompt


def test_prediction_markets_tool_fetches_only_live_odds(monkeypatch, freeze_today):
    request = Mock(return_value={"events": []})
    monkeypatch.setattr(polymarket, "_request", request)
    tool = prediction_markets_tools.get_prediction_markets
    historical = tool.invoke({"topic": "Fed rate cut", "curr_date": "2026-12-06"})
    assert "only serves live odds" in historical and "2026-12-06" in historical
    request.assert_not_called()
    live = tool.invoke({"topic": "Fed rate cut", "curr_date": "2026-12-07", "limit": 3})
    request.assert_called_once_with("public-search", {"q": "Fed rate cut", "limit_per_type": 20})
    assert "No open prediction markets matched" in live


@pytest.mark.parametrize(("curr_date", "historical"), [("2026-05-05", True), ("2026-12-13", False)])
def test_fred_only_requests_vintages_for_historical_dates(monkeypatch, freeze_today, curr_date, historical):
    request = Mock(side_effect=[
        {"seriess": [{"title": "CPI"}]},
        {"observations": [{"date": "2026-03-01", "value": "300"}]},
    ])
    monkeypatch.setattr(fred, "_request", request)
    report = fred.get_macro_data("cpi", curr_date)
    metadata, observations = request.call_args_list
    assert metadata.args == ("series", {"series_id": "CPIAUCSL"})
    assert observations.args[0] == "series/observations"
    params = observations.args[1]
    assert params["observation_end"] == curr_date
    assert "| 2026-03-01 | 300 |" in report
    if historical:
        assert params["realtime_start"] == params["realtime_end"] == curr_date
        assert f"- Values as published on {curr_date}\n" in report
    else:
        assert "realtime_start" not in params and "realtime_end" not in params
        assert "Values as published" not in report


def test_fred_400_never_retries_without_vintage(monkeypatch, freeze_today):
    get = Mock(side_effect=[
        Mock(status_code=200, **{"json.return_value": {"seriess": [{"title": "CPI"}]}}),
        Mock(status_code=400, **{"json.return_value": {"error_message": "No vintage available"}}),
    ])
    monkeypatch.setenv("FRED_API_KEY", "fake")
    monkeypatch.setattr(fred.requests, "get", get)
    out = interface.route_to_vendor("get_macro_indicators", "cpi", "2026-05-05", 365)
    assert "DATA_UNAVAILABLE" in out and "No vintage available" in out
    assert get.call_count == 2
    observation_request = get.call_args_list[1]
    assert observation_request.args[0].endswith("/series/observations")
    assert observation_request.kwargs["params"]["realtime_start"] == "2026-05-05"
    assert observation_request.kwargs["params"]["realtime_end"] == "2026-05-05"


def test_decision_cache_ignores_old_rules_without_rewriting(tmp_path, caplog):
    path = tmp_path / "decisions.jsonl"
    current, legacy, outdated = (EvalPoint("INTC", f"2026-07-{day:02d}") for day in (1, 2, 3))
    cache = DecisionCache(path)
    cache.put("strategy", current, "Buy")
    assert json.loads(path.read_text())["data_rules"] == DATA_RULES_VERSION == 2
    with path.open("a", encoding="utf-8") as handle:
        for entry in (
            {"strategy": "strategy", "key": legacy.key, "rating": "Hold"},
            {"strategy": "strategy", "key": outdated.key, "rating": "Sell", "data_rules": 1},
        ):
            handle.write(json.dumps(entry) + "\n")
    before = path.read_bytes()
    loaded = DecisionCache(path)
    assert loaded.get("strategy", current) == "Buy"
    assert loaded.get("strategy", legacy) is None and loaded.get("strategy", outdated) is None
    assert path.read_bytes() == before
    assert len(caplog.records) == 1
    assert "Ignored 2 cached decision(s)" in caplog.text and "look-ahead" in caplog.text


@pytest.mark.parametrize("tool", [
    fundamental_data_tools.get_balance_sheet, fundamental_data_tools.get_cashflow,
    fundamental_data_tools.get_income_statement, prediction_markets_tools.get_prediction_markets,
])
def test_tool_schemas_require_curr_date(tool):
    assert "curr_date" in tool.args_schema.model_json_schema()["required"]
