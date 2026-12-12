"""Availability rules shared by vendors that serve live or undated data."""

from datetime import date, timedelta

LIVE_WINDOW_DAYS = 5

# Neither vendor includes filing dates in its statements, and Yahoo's filing
# list has gaps. The slowest SEC 10-Q and 10-K for INTC, AMD, AAPL, NVDA and JPM
# since 2015 took 45 and 59 days. Allow for Yahoo moving fiscal ends to the
# calendar month end (Intel's June 27 becomes June 30). Outside the US,
# half-year and annual reports can take three and four months respectively.
# SEC EDGAR uses actual filing dates and needs no inferred lag.
_PUBLICATION_LAGS = {
    "us_listed": {"quarterly": 50, "annual": 90},
    "other": {"quarterly": 90, "annual": 120},
}


def is_historical(curr_date: str | None) -> bool:
    """Treat recent session dates as live across weekends, holidays and time zones.

    An analyst in Asia may use yesterday's US session date. Hiding a quarter
    filed two weeks ago from that run costs more than a few days of staleness.
    Backtests hold 21 days by default and score only settled windows, so their
    dates fall outside the live window.
    """
    if not curr_date:
        return False
    return (date.today() - date.fromisoformat(curr_date)).days > LIVE_WINDOW_DAYS


def is_published(period_end: date, curr_date: str, *, annual: bool, us_listed: bool) -> bool:
    """Infer availability conservatively when a vendor omits the filing date."""
    lag = _PUBLICATION_LAGS["us_listed" if us_listed else "other"]["annual" if annual else "quarterly"]
    return period_end + timedelta(days=lag) <= date.fromisoformat(curr_date)


def is_us_listed(canonical_symbol: str) -> bool:
    """Yahoo uses a dot for exchange suffixes and a hyphen for US share classes."""
    return "." not in canonical_symbol
