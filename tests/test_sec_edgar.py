"""SEC EDGAR statement resolution and routing with mocked HTTP."""

import csv
from datetime import date
from unittest.mock import Mock

import pytest
import requests

from tradingagents.dataflows import interface, sec_edgar
from tradingagents.dataflows.config import set_config
from tradingagents.dataflows.errors import (
    NoMarketDataError,
    VendorNotConfiguredError,
    VendorRateLimitError,
)

pytestmark = pytest.mark.unit

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK0000050863.json"
USER_AGENT = "Test Client  contact@example.com"
OCF = "NetCashProvidedByUsedInOperatingActivities"
CAPEX = "PaymentsToAcquirePropertyPlantAndEquipment"
NET_INCOME = "NetIncomeLoss"
OPERATING_INCOME = "OperatingIncomeLoss"
EPS = "EarningsPerShareDiluted"
Q1_2026 = "2026-03-28"
Q2_2026 = "2026-06-27"
Q3_2026 = "2026-09-26"
FY2025 = "2025-12-27"
FY2026_START = "2025-12-28"
H1_2026_ACCESSION = "0000050863-26-000157"
FCF_LINE = "Free Cash Flow (simplified: OCF - capex)"


def _fact(start, end, value, filed, form="10-Q", *, accession=None):
    fact = {
        "end": end, "val": value, "filed": filed, "form": form,
        "accn": accession or f"0000050863-{filed[2:4]}-{filed[5:7]}{filed[8:10]}00",
    }
    if start is not None:
        fact["start"] = start
    return fact


def _add(gaap, tag, *facts, unit="USD"):
    gaap.setdefault(tag, {"units": {}})["units"].setdefault(unit, []).extend(facts)


@pytest.fixture
def gaap():
    facts = {}
    for end, filed, accession, ocf, capex in (
        (Q1_2026, "2026-04-24", None, 1096, 3636),
        (Q2_2026, "2026-07-24", H1_2026_ACCESSION, 8102, 6192),
        (Q3_2026, "2026-10-30", None, 13184, 10216),
    ):
        _add(facts, OCF, _fact(FY2026_START, end, ocf, filed, accession=accession))
        _add(facts, CAPEX, _fact(FY2026_START, end, capex, filed, accession=accession))
    _add(
        facts, OCF,
        _fact("2024-12-29", "2025-09-27", 5409, "2025-10-31"),
        _fact("2024-12-29", FY2025, 9697, "2026-01-23", "10-K"),
        _fact("2020-12-27", "2021-03-27", 5548, "2021-04-23"),
        _fact("2020-12-27", "2021-03-27", 5348, "2022-04-29"),
        _fact("2020-12-27", "2021-06-26", 14294, "2021-07-23"),
        _fact("2020-12-27", "2021-06-26", 14149, "2022-07-29"),
    )
    _add(facts, NET_INCOME, _fact(FY2026_START, Q1_2026, 1, "2026-04-24"))
    _add(facts, "Assets", _fact(None, Q1_2026, 10, "2026-04-24"))
    return facts


@pytest.fixture(autouse=True)
def api(monkeypatch, gaap):
    responses = {
        TICKERS_URL: {
            "0": {"cik_str": 50863, "ticker": "INTC", "title": "INTEL CORP"},
            "1": {"cik_str": 12345, "ticker": "0700", "title": "TEST ISSUER"},
            "2": {"cik_str": 12346, "ticker": "BP", "title": "TEST ISSUER"},
            "3": {"cik_str": 12347, "ticker": "BRK-B", "title": "TEST ISSUER"},
        },
        FACTS_URL: {"entityName": "INTEL CORP", "facts": {"us-gaap": gaap}},
    }

    def get(url, *, headers, timeout):
        payload = responses[url]
        status = payload if isinstance(payload, int) else 200
        response = Mock(status_code=status)
        response.json.return_value = payload
        if status >= 400:
            response.raise_for_status.side_effect = requests.HTTPError(str(status))
        return response

    http = Mock(side_effect=get)
    monkeypatch.setattr(requests, "get", http)
    monkeypatch.setenv("SEC_EDGAR_USER_AGENT", USER_AGENT)
    sec_edgar._ticker_map.cache_clear()
    sec_edgar._company_facts.cache_clear()
    yield http, responses
    sec_edgar._ticker_map.cache_clear()
    sec_edgar._company_facts.cache_clear()


def _resolve(statement="cashflow", freq="quarterly", curr_date=None):
    return sec_edgar.resolve_filed_statement("INTC", statement, freq, curr_date)


def _csv_rows(report):
    return list(csv.reader(line for line in report.splitlines() if not line.startswith("#")))


@pytest.mark.parametrize(("cutoff", "visible"), [("2026-07-23", False), ("2026-07-24", True)])
def test_cutoff_uses_filing_date_and_includes_same_day(cutoff, visible):
    assert (Q2_2026 in _resolve(curr_date=cutoff).periods) is visible


def test_a_later_filed_value_is_invisible_before_its_filing_date(gaap):
    """Intel's 2024 10-Q really does carry -2,484 for this span.

    It is a tagging slip, not a restatement: the figure is H1 2023's, filed under
    H1 2022 dates. Nothing in the data distinguishes the two, which is one more
    reason a historical run must not see values filed after its own date.
    """
    start, q1, h1 = "2021-12-26", "2022-04-02", "2022-07-02"
    # The synthetic Q1 and net income facts make the real H1 figures resolvable.
    _add(gaap, NET_INCOME, _fact(start, q1, 1, "2022-04-29"), _fact(start, h1, 3, "2022-07-29"))
    _add(
        gaap, OPERATING_INCOME,
        _fact(start, q1, 1000, "2022-04-29"),
        _fact(start, h1, 3641, "2022-07-29"),
        _fact(start, h1, -2484, "2024-08-02"),
    )
    before = _resolve("income", curr_date="2024-08-01").rows["Operating Income"][h1]
    after = _resolve("income", curr_date="2024-08-02").rows["Operating Income"][h1]
    assert (before.value, before.sources[0].value) == (2641, 3641)
    assert (after.value, after.sources[0].value) == (-3484, -2484)


def test_quarterly_cash_flows_include_q2_q3_and_q4():
    statement = _resolve()
    values = statement.rows["Operating Cash Flow"]
    assert len(statement.periods) == 5
    assert statement.periods[:4] == (Q3_2026, Q2_2026, Q1_2026, FY2025)
    assert [values[end].value for end in (Q2_2026, Q3_2026, FY2025)] == [7006, 5082, 4288]
    assert values[Q1_2026].value == 1096
    assert not values[Q1_2026].derived
    assert values[Q2_2026].derived
    assert [source.end for source in values[Q2_2026].sources] == [Q2_2026, Q1_2026]
    assert FCF_LINE not in statement.rows


@pytest.mark.parametrize(
    ("cutoff", "value", "filing_dates"),
    [
        ("2022-05-15", 8746, ("2021-07-23", "2021-04-23")),
        ("2022-12-31", 8801, ("2022-07-29", "2022-04-29")),
    ],
)
def test_subtraction_uses_shorter_fact_known_when_longer_fact_was_filed(cutoff, value, filing_dates):
    resolved = _resolve(curr_date=cutoff).rows["Operating Cash Flow"]["2021-06-26"]
    assert resolved.value == value
    assert tuple(source.filed for source in resolved.sources) == filing_dates


@pytest.mark.parametrize("shorter_start", [None, "2025-12-29"])
def test_quarter_is_missing_without_a_matching_start(gaap, shorter_start):
    tag = "NetCashProvidedByUsedInInvestingActivities"
    _add(gaap, tag, _fact(FY2026_START, Q2_2026, 4, "2026-07-24"))
    if shorter_start is not None:
        _add(gaap, tag, _fact(shorter_start, Q1_2026, 1, "2026-04-24"))
    assert Q2_2026 not in _resolve().rows.get("Investing Cash Flow", {})


def test_direct_quarter_wins_and_ties_use_highest_accession(gaap):
    _add(
        gaap, OCF,
        _fact("2026-03-29", Q2_2026, 7005, "2026-07-24", "8-K/A", accession="0000050863-26-000160"),
        _fact("2026-03-29", Q2_2026, 7004, "2026-07-24", accession="0000050863-26-000159"),
    )
    value = _resolve().rows["Operating Cash Flow"][Q2_2026]
    assert value.value == 7005
    assert not value.derived
    assert value.sources[0].form == "8-K/A"


def test_shortest_longer_fact_with_a_matching_predecessor_wins(gaap):
    _add(
        gaap, OCF,
        _fact("2026-03-29", Q3_2026, 12089, "2026-10-30"),
        _fact("2026-03-29", Q2_2026, 7006, "2026-07-24"),
        _fact("2026-04-05", Q3_2026, 12000, "2026-10-30"),
    )
    value = _resolve().rows["Operating Cash Flow"][Q3_2026]
    assert value.value == 5083
    assert [fact.start for fact in value.sources] == ["2026-03-29", "2026-03-29"]


def test_eps_uses_per_share_units_and_is_never_derived(gaap):
    _add(gaap, NET_INCOME, _fact(FY2026_START, Q2_2026, 3, "2026-07-24"))
    _add(
        gaap, EPS,
        _fact(FY2026_START, Q1_2026, 0.125, "2026-04-24"),
        _fact(FY2026_START, Q2_2026, 0.5, "2026-07-24"),
        unit="USD/shares",
    )
    _add(gaap, EPS, _fact("2026-03-29", Q2_2026, 1, "2026-07-24"))
    eps = _resolve("income").rows["Diluted EPS"]
    assert Q2_2026 not in eps
    assert eps[Q1_2026].value == 0.125
    assert _csv_rows(sec_edgar.get_income_statement("INTC"))[-1] == ["Diluted EPS", EPS, "", "0.125"]


def test_twelve_month_10q_cash_flow_does_not_create_an_annual_period(gaap):
    _add(gaap, OCF, _fact("2025-06-29", Q2_2026, 15000, "2026-07-24"))
    result = _resolve(freq="AnNuAl")
    assert result.periods == (FY2025,)
    assert result.rows["Operating Cash Flow"][FY2025].value == 9697


def test_53_week_year_and_14_week_quarter_are_accepted(gaap):
    end = "2024-01-06"
    _add(
        gaap, NET_INCOME,
        _fact("2023-01-01", end, 123, "2024-02-02", "10-KT/A"),
        _fact("2023-10-01", end, 34, "2024-02-02", "10-KT/A"),
    )
    for freq, expected in (("annual", 123), ("quarterly", 34)):
        value = _resolve("income", freq).rows["Net Income"][end]
        assert value.value == expected
        assert not value.derived


def test_balance_columns_use_assets_and_only_annual_needs_a_fiscal_year_end(gaap):
    _add(gaap, "Assets", _fact(None, FY2025, 11, "2026-01-23", "10-K"))
    _add(gaap, "InventoryNet", _fact(None, Q2_2026, 6, "2026-07-24"))
    _add(gaap, "LiabilitiesAndStockholdersEquity", _fact(None, FY2025, 11, "2026-01-23", "10-K"))
    _add(gaap, "LongTermDebtNoncurrent", _fact(None, FY2025, 2, "2026-01-23", "10-K"))
    quarterly = _resolve("balance")
    annual = _resolve("balance", "annual")
    assert quarterly.periods == (Q1_2026, FY2025)
    assert annual.periods == (FY2025,)
    assert set(annual.rows) == {"Total Assets", "Long Term Debt Noncurrent"}


def test_annual_periods_are_limited_to_four_newest(gaap):
    for year in range(2018, 2024):
        _add(gaap, NET_INCOME, _fact(f"{year}-01-01", f"{year}-12-31", 1, f"{year + 1}-02-01", "10-K"))
    assert _resolve("income", "annual").periods == tuple(f"{y}-12-31" for y in range(2023, 2019, -1))


def test_tag_fallback_is_per_period_and_preserves_a_filed_zero(gaap):
    alternate_tag = "RevenueFromContractWithCustomerExcludingAssessedTax"
    _add(gaap, NET_INCOME, _fact(FY2026_START, Q2_2026, 3, "2026-07-24"))
    _add(gaap, "Revenues", _fact(FY2026_START, Q1_2026, 0, "2026-04-24"))
    _add(
        gaap, alternate_tag,
        _fact(FY2026_START, Q1_2026, 1, "2026-04-24"),
        _fact("2026-03-29", Q2_2026, 2, "2026-07-24"),
    )
    _add(gaap, "GrossProfit", _fact(FY2026_START, Q1_2026, 9, "2026-04-24"), unit="CAD")
    rows = _resolve("income").rows
    assert "Gross Profit" not in rows
    assert rows["Total Revenue"][Q1_2026].value == 0
    assert rows["Total Revenue"][Q2_2026].sources[0].tag == alternate_tag
    assert _csv_rows(sec_edgar.get_income_statement("INTC"))[1] == [
        "Total Revenue", f"{alternate_tag}; Revenues", "2", "0",
    ]


def test_capex_does_not_subtract_across_tags_and_fcf_requires_capex(gaap):
    gaap.pop(CAPEX)
    _add(gaap, CAPEX, _fact(FY2026_START, Q2_2026, 6192, "2026-07-24"))
    _add(gaap, "PaymentsToAcquireProductiveAssets", _fact(FY2026_START, Q1_2026, 3636, "2026-04-24"))
    rows = _csv_rows(sec_edgar.get_cashflow("INTC"))
    assert rows[2] == ["Capital Expenditure", "PaymentsToAcquireProductiveAssets", "", "", "3636", "", ""]
    assert rows[3] == [FCF_LINE, "computed", "", "", "-2540", "", ""]
    assert FCF_LINE not in sec_edgar.get_cashflow("INTC", "annual")


def test_foreign_filer_has_no_eligible_facts(gaap, api):
    gaap.clear()
    foreign_fact = _fact("2025-01-01", "2025-12-31", 1, "2026-03-01", "20-F")
    _add(gaap, NET_INCOME, foreign_fact)
    _, responses = api
    ifrs = responses[FACTS_URL]["facts"].setdefault("ifrs-full", {})
    _add(ifrs, NET_INCOME, {**foreign_fact, "form": "10-K"})
    with pytest.raises(NoMarketDataError, match="no 10-K/10-Q US-GAAP facts"):
        _resolve("income", "annual", "2026-04-01")


@pytest.mark.parametrize("ticker", ["UNKNOWN", "0700.HK", "BP.L", "BRK.B"])
def test_symbol_lookup_only_uses_exact_canonical_match(ticker, api):
    http, _ = api
    with pytest.raises(NoMarketDataError, match="not an SEC registrant") as exc:
        sec_edgar.get_balance_sheet(ticker)
    assert exc.value.canonical == ticker
    http.assert_called_once_with(TICKERS_URL, headers={"User-Agent": USER_AGENT}, timeout=30)


def test_nothing_filed_by_cutoff_has_its_own_detail():
    with pytest.raises(NoMarketDataError, match="nothing filed on or before 2021-01-01"):
        _resolve(curr_date="2021-01-01")


@pytest.mark.parametrize(
    ("statement", "freq", "cutoff"),
    [("profit", "quarterly", None), ("income", "weekly", None), ("income", "annual", "2026-02-30")],
)
def test_invalid_arguments_fail_before_http(statement, freq, cutoff, api):
    with pytest.raises(ValueError):
        _resolve(statement, freq, cutoff)
    api[0].assert_not_called()


@pytest.mark.parametrize("user_agent", [None, "", "  "])
def test_missing_user_agent_fails_without_http(monkeypatch, user_agent, api):
    if user_agent is None:
        monkeypatch.delenv("SEC_EDGAR_USER_AGENT")
    else:
        monkeypatch.setenv("SEC_EDGAR_USER_AGENT", user_agent)
    with pytest.raises(SecEdgarConfigError, match="Your Name your-email@example.com") as exc:
        sec_edgar.get_income_statement("INTC")
    assert isinstance(exc.value, VendorNotConfiguredError)
    api[0].assert_not_called()


SecEdgarConfigError = sec_edgar.SecEdgarNotConfiguredError


@pytest.mark.parametrize(
    ("status", "error", "detail"),
    [
        (403, SecEdgarConfigError, "User-Agent was not accepted.*request-rate threshold"),
        (429, VendorRateLimitError, "rate limit"),
        (500, requests.HTTPError, "500"),
    ],
)
def test_http_errors_are_mapped(status, error, detail, api):
    api[1][FACTS_URL] = status
    with pytest.raises(error, match=detail):
        _resolve()


def test_http_404_returns_none_and_a_missing_statement(api):
    api[1][FACTS_URL] = 404
    assert sec_edgar._get_json(FACTS_URL) is None
    with pytest.raises(NoMarketDataError, match="no 10-K/10-Q US-GAAP facts"):
        _resolve()


def test_http_reads_and_sends_the_current_user_agent_verbatim(api, monkeypatch):
    http, _ = api
    sec_edgar._get_json(TICKERS_URL)
    later_agent = "Another  Client contact2@example.com"
    monkeypatch.setenv("SEC_EDGAR_USER_AGENT", later_agent)
    sec_edgar._get_json(FACTS_URL)
    assert [call.kwargs for call in http.call_args_list] == [
        {"headers": {"User-Agent": USER_AGENT}, "timeout": 30},
        {"headers": {"User-Agent": later_agent}, "timeout": 30},
    ]


def test_tools_share_one_companyfacts_request_and_refresh_the_next_day(api, monkeypatch):
    class TestDate(date):
        current = date(2026, 12, 12)

        @classmethod
        def today(cls):
            return cls.current

    monkeypatch.setattr(sec_edgar, "date", TestDate)
    assert "INTEL CORP" in sec_edgar.get_income_statement(" intc ")
    sec_edgar.get_balance_sheet("INTC")
    sec_edgar.get_cashflow("INTC", curr_date="2026-07-24")
    http, _ = api
    assert [call.args[0] for call in http.call_args_list] == [TICKERS_URL, FACTS_URL]
    TestDate.current = date(2026, 12, 13)
    sec_edgar.get_cashflow("INTC")
    assert [call.args[0] for call in http.call_args_list] == [TICKERS_URL, FACTS_URL] * 2
    assert sec_edgar._company_facts.cache_info().maxsize == 8


def test_rendered_provenance_and_simplified_free_cash_flow():
    report = sec_edgar.get_cashflow("INTC", curr_date="2026-07-24")
    assert report.startswith("# Cash Flow data for INTC (quarterly) from SEC EDGAR filings — INTEL CORP, CIK 0000050863\n")
    assert "# Point in time: only filings dated on or before 2026-07-24, at the values known then." in report
    assert "positive = cash out" in report
    assert "not a company-defined figure" in report
    assert (
        f"# {Q2_2026}: 10-Q filed 2026-07-24, accession {H1_2026_ACCESSION}; "
        "10-Q filed 2026-04-24, accession 0000050863-26-042400"
    ) in report.splitlines()
    assert "# Derived by subtracting year-to-date figures" in report
    assert (
        f"#   {Q2_2026}: Operating Cash Flow, Capital Expenditure = "
        f"{FY2026_START}..{Q2_2026} minus {FY2026_START}..{Q1_2026}"
    ) in report.splitlines()
    header, ocf, capex, fcf = _csv_rows(report)
    assert header[:4] == ["Line item", "XBRL tag", Q2_2026, Q1_2026]
    assert ocf[:4] == ["Operating Cash Flow", OCF, "7006", "1096"]
    assert capex[:4] == ["Capital Expenditure", CAPEX, "2556", "3636"]
    assert fcf[:4] == [FCF_LINE, "computed", "4450", "-2540"]
    assert "# Point in time: latest filings." in sec_edgar.get_cashflow("INTC", curr_date="")


def test_derivation_note_names_only_the_derived_lines(gaap):
    """A filed line beside a derived one must not be described as a subtraction."""
    _add(gaap, NET_INCOME, _fact("2026-03-29", Q2_2026, 3, "2026-07-24"))
    _add(
        gaap, "RestructuringCharges",
        _fact(FY2026_START, Q1_2026, 3965, "2026-04-24"),
        _fact(FY2026_START, Q2_2026, 3967, "2026-07-24"),
    )
    report = sec_edgar.get_income_statement("INTC")
    note, = (line for line in report.splitlines() if line.startswith("#   "))
    assert note.startswith(f"#   {Q2_2026}: Restructuring = ")
    assert "Net Income" not in note


@pytest.mark.parametrize(("ticker", "configured"), [("0700.HK", True), ("INTC", False)])
def test_statement_routing_falls_through_to_yfinance(ticker, configured, api, monkeypatch):
    set_config({"data_vendors": {"fundamental_data": "sec_edgar,yfinance"}})
    if not configured:
        monkeypatch.delenv("SEC_EDGAR_USER_AGENT")
    yfinance = Mock(return_value="YF")
    monkeypatch.setitem(interface.VENDOR_METHODS["get_cashflow"], "yfinance", yfinance)
    assert interface.route_to_vendor("get_cashflow", ticker) == "YF"
    yfinance.assert_called_once_with(ticker)
    assert api[0].call_count == int(configured)


def test_default_config_only_calls_yfinance_and_registration_is_last(monkeypatch):
    assert "sec_edgar" in interface.VENDOR_LIST
    for method in ("get_cashflow", "get_income_statement", "get_balance_sheet"):
        vendors = interface.VENDOR_METHODS[method]
        assert list(vendors)[-1] == "sec_edgar"
        assert vendors["sec_edgar"] is getattr(sec_edgar, method)
        edgar = Mock()
        monkeypatch.setitem(vendors, "sec_edgar", edgar)
        monkeypatch.setitem(vendors, "yfinance", Mock(return_value="YF"))
        assert interface.route_to_vendor(method, "INTC") == "YF"
        edgar.assert_not_called()


def test_fundamentals_routing_uses_yfinance_with_sec_edgar_chain(api, monkeypatch):
    set_config({"data_vendors": {"fundamental_data": "sec_edgar,yfinance"}})
    vendors = interface.VENDOR_METHODS["get_fundamentals"]
    assert "sec_edgar" not in vendors
    yfinance = Mock(return_value="YF")
    monkeypatch.setitem(vendors, "yfinance", yfinance)
    assert interface.route_to_vendor("get_fundamentals", "INTC", "2026-07-24") == "YF"
    yfinance.assert_called_once_with("INTC", "2026-07-24")
    api[0].assert_not_called()
