import json
from datetime import date

from .alpha_vantage_common import _make_api_request
from .errors import NoMarketDataError
from .point_in_time import is_historical, is_published, is_us_listed
from .symbol_utils import normalize_symbol


def _report_period_end(report) -> date | None:
    try:
        return date.fromisoformat(report["fiscalDateEnding"])
    except (KeyError, TypeError, ValueError):
        return None


def _filter_reports_by_date(result, curr_date: str | None, *, symbol: str):
    """Use inferred filing lags when a fiscal period could predate its release."""
    if not curr_date:
        return result
    historical = is_historical(curr_date)
    if not historical and not isinstance(result, str):
        return result

    try:
        payload = json.loads(result) if isinstance(result, str) else result
    except json.JSONDecodeError:
        payload = None
    if not isinstance(payload, dict):
        if historical:
            raise NoMarketDataError(symbol, normalize_symbol(symbol), "no filterable statement payload")
        return result

    if historical:
        payload = payload.copy()
        annual_reports = payload.get("annualReports")
        months = {
            end.month for report in annual_reports if (end := _report_period_end(report)) is not None
        } if isinstance(annual_reports, list) else set()
        us_listed = is_us_listed(normalize_symbol(symbol))

    for key in ("annualReports", "quarterlyReports"):
        reports = payload.get(key)
        if not isinstance(reports, list):
            continue
        if not historical:
            payload[key] = [r for r in reports if r.get("fiscalDateEnding", "") <= curr_date]
            continue

        # Q4 is published with the annual statement. Unknown year ends use
        # the same conservative lag because any quarter could be Q4.
        payload[key] = [
            report for report in reports
            if (end := _report_period_end(report)) is not None
            and is_published(
                end, curr_date, us_listed=us_listed,
                annual=key == "annualReports" or not months or end.month in months,
            )
        ]
    return json.dumps(payload)


_OVERVIEW_IDENTITY_FIELDS = (
    "Symbol", "AssetType", "Name", "Exchange", "Currency", "Country", "Sector", "Industry", "FiscalYearEnd",
)


def get_fundamentals(ticker: str, curr_date: str = None) -> str:
    """
    Retrieve comprehensive fundamental data for a given ticker symbol using Alpha Vantage.

    Args:
        ticker (str): Ticker symbol of the company
        curr_date (str): Analysis date in yyyy-mm-dd

    Returns:
        str: Company overview data including financial ratios and key metrics
    """
    result = _make_api_request("OVERVIEW", {"symbol": ticker})
    if not is_historical(curr_date):
        return result

    try:
        payload = json.loads(result) if isinstance(result, str) else result
    except json.JSONDecodeError:
        payload = None
    if not isinstance(payload, dict) or not payload:
        raise NoMarketDataError(ticker, normalize_symbol(ticker), "no usable company overview")

    identity = {key: payload[key] for key in _OVERVIEW_IDENTITY_FIELDS if key in payload}
    identity["PointInTimeNote"] = (
        "All other overview fields were withheld because Alpha Vantage serves only current "
        f"values, which would come from after {curr_date}. Use the financial statements and "
        "the verified fundamentals snapshot. Do not estimate withheld values."
    )
    return json.dumps(identity)


def get_balance_sheet(ticker: str, freq: str = "quarterly", curr_date: str = None):
    """Retrieve balance sheet data for a given ticker symbol using Alpha Vantage."""
    result = _make_api_request("BALANCE_SHEET", {"symbol": ticker})
    return _filter_reports_by_date(result, curr_date, symbol=ticker)


def get_cashflow(ticker: str, freq: str = "quarterly", curr_date: str = None):
    """Retrieve cash flow statement data for a given ticker symbol using Alpha Vantage."""
    result = _make_api_request("CASH_FLOW", {"symbol": ticker})
    return _filter_reports_by_date(result, curr_date, symbol=ticker)


def get_income_statement(ticker: str, freq: str = "quarterly", curr_date: str = None):
    """Retrieve income statement data for a given ticker symbol using Alpha Vantage."""
    result = _make_api_request("INCOME_STATEMENT", {"symbol": ticker})
    return _filter_reports_by_date(result, curr_date, symbol=ticker)

