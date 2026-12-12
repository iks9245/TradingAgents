"""Point-in-time US-GAAP financial statements from SEC EDGAR companyfacts.

Every other fundamentals source here is a vendor's reading of a filing. This is
the filing: XBRL-tagged values, each with the accession number it came from.

Three properties of the data shape the module. A figure becomes public on its
*filing* date, weeks after the period it covers, so the look-ahead cutoff keys
on ``filed`` and never on the period end. Each filing repeats earlier periods,
sometimes at a restated value, so "the" value of a period depends on the date it
is asked for. And 10-Q cash flows are year-to-date, so most standalone quarters
exist only as a subtraction, which is labelled as one wherever it is printed.

Non-GAAP measures, a company-defined free cash flow included, are not in this
API at all: companies publish them in press releases rather than tag them.
"""

import csv
import os
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from io import StringIO
from threading import Lock

import requests

from .errors import NoMarketDataError, VendorNotConfiguredError, VendorRateLimitError
from .symbol_utils import normalize_symbol

_TICKER_URL = "https://www.sec.gov/files/company_tickers.json"
_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
# lru_cache alone can duplicate a cold fetch when statement tools run in parallel.
_CACHE_LOCK = Lock()
_ANNUAL_FORMS = {"10-K", "10-K/A", "10-KT", "10-KT/A"}
_FORMS = _ANNUAL_FORMS | {"10-Q", "10-Q/A", "10-QT", "10-QT/A", "8-K", "8-K/A"}
_EPS_TAG = "EarningsPerShareDiluted"
_ANCHORS = {"income": "Net Income", "balance": "Total Assets", "cashflow": "Operating Cash Flow"}
_TITLES = {"income": "Income Statement", "balance": "Balance Sheet", "cashflow": "Cash Flow"}
_LINES = {
    "income": {
        "Total Revenue": (
            "Revenues",
            "RevenueFromContractWithCustomerExcludingAssessedTax",
            "RevenueFromContractWithCustomerIncludingAssessedTax",
            "SalesRevenueNet",
        ),
        "Cost Of Revenue": ("CostOfRevenue", "CostOfGoodsAndServicesSold"),
        "Gross Profit": ("GrossProfit",),
        "Research And Development": ("ResearchAndDevelopmentExpense",),
        "Selling General And Administration": ("SellingGeneralAndAdministrativeExpense",),
        "Restructuring": ("RestructuringCharges",),
        "Operating Income": ("OperatingIncomeLoss",),
        "Net Income": ("NetIncomeLoss",),
        "Diluted EPS": (_EPS_TAG,),
    },
    "balance": {
        "Total Assets": ("Assets",),
        "Total Liabilities": ("Liabilities",),
        "Stockholders Equity": ("StockholdersEquity",),
        "Cash And Cash Equivalents": ("CashAndCashEquivalentsAtCarryingValue",),
        "Current Assets": ("AssetsCurrent",),
        "Current Liabilities": ("LiabilitiesCurrent",),
        "Inventory": ("InventoryNet",),
        "Long Term Debt Noncurrent": ("LongTermDebtNoncurrent",),
        "Debt Current": ("DebtCurrent",),
        "Long Term Debt Current": ("LongTermDebtCurrent",),
    },
    "cashflow": {
        "Operating Cash Flow": ("NetCashProvidedByUsedInOperatingActivities",),
        "Capital Expenditure": (
            "PaymentsToAcquirePropertyPlantAndEquipment",
            "PaymentsToAcquireProductiveAssets",
        ),
        "Investing Cash Flow": ("NetCashProvidedByUsedInInvestingActivities",),
        "Financing Cash Flow": ("NetCashProvidedByUsedInFinancingActivities",),
        "Stock Based Compensation": ("ShareBasedCompensation",),
        "Dividends Paid": ("PaymentsOfDividends",),
        "Repurchase Of Stock": ("PaymentsForRepurchaseOfCommonStock",),
    },
}


class SecEdgarNotConfiguredError(VendorNotConfiguredError):
    """The SEC client identity is missing or the SEC refused the client."""


@dataclass(frozen=True)
class FiledFact:
    tag: str
    start: str | None
    end: str
    value: float
    form: str
    filed: str
    accession: str


@dataclass(frozen=True)
class FiledValue:
    value: float
    sources: tuple[FiledFact, ...]

    @property
    def derived(self) -> bool:
        return len(self.sources) > 1


@dataclass(frozen=True)
class FiledStatement:
    entity: str
    cik: int
    periods: tuple[str, ...]
    rows: dict[str, dict[str, FiledValue]]


def _user_agent() -> str:
    user_agent = os.getenv("SEC_EDGAR_USER_AGENT", "")
    if not user_agent.strip():
        raise SecEdgarNotConfiguredError(
            'Set SEC_EDGAR_USER_AGENT to your name and contact address, '
            'e.g. "Your Name your-email@example.com".'
        )
    return user_agent


def _get_json(url: str) -> dict | None:
    response = requests.get(url, headers={"User-Agent": _user_agent()}, timeout=30)
    if response.status_code == 429:
        raise VendorRateLimitError("SEC EDGAR rate limit exceeded.")
    if response.status_code == 403:
        raise SecEdgarNotConfiguredError(
            "SEC refused the client. Either the User-Agent was not accepted (SEC wants "
            "a contact address in SEC_EDGAR_USER_AGENT) or its request-rate threshold "
            "was exceeded. The SEC's 403 page does not distinguish them."
        )
    if response.status_code == 404:
        return None
    response.raise_for_status()
    return response.json()


@lru_cache(maxsize=1)
def _ticker_map(_day: str) -> dict:
    return {entry["ticker"]: entry for entry in (_get_json(_TICKER_URL) or {}).values()}


@lru_cache(maxsize=8)
def _company_facts(cik: int, _day: str) -> dict | None:
    return _get_json(_FACTS_URL.format(cik=cik))


def _days_between(start: str, end: str) -> int:
    return (date.fromisoformat(end) - date.fromisoformat(start)).days


def _eligible_facts(gaap: dict, tags: set[str], annual: bool) -> Iterator[FiledFact]:
    for tag, concept in gaap.items():
        if tag not in tags and not annual:
            continue
        unit = "USD/shares" if tag == _EPS_TAG else "USD"
        for fact in concept["units"].get(unit, ()):
            form = fact["form"]
            if form not in _FORMS or not isinstance(fact.get("val"), (int, float)):
                continue
            if tag in tags or form in _ANNUAL_FORMS:
                yield FiledFact(
                    tag, fact.get("start"), fact["end"], fact["val"],
                    form, fact["filed"], fact["accn"],
                )


def _vintage(fact: FiledFact) -> tuple[str, str]:
    return fact.filed, fact.accession


def _resolve_value(
    history: list[FiledFact], end: str, statement: str, annual: bool
) -> FiledValue | None:
    # Histories are newest first, including older filings needed for subtraction.
    latest: dict[str | None, FiledFact] = {}
    for fact in history:
        if fact.end == end:
            latest.setdefault(fact.start, fact)
    if statement == "balance":
        fact = latest.get(None)
        return FiledValue(fact.value, (fact,)) if fact is not None else None

    low, high = (350, 380) if annual else (80, 100)
    longer_facts = []
    for start, fact in latest.items():
        if start is None:
            continue
        duration = _days_between(start, end)
        if low <= duration <= high:
            return FiledValue(fact.value, (fact,))
        # Share counts change between periods, so subtracting EPS is invalid.
        if not annual and fact.tag != _EPS_TAG and 100 < duration <= 380:
            longer_facts.append((duration, fact))

    # The shorter span must be the one known when the longer was filed. Taking its
    # latest value instead mixes vintages: Intel restated Q1 2021 cash flow before
    # it restated H1, and between the two filings that yields a Q2 nobody reported.
    for _, longer in sorted(longer_facts, key=lambda candidate: candidate[0]):
        for shorter in history:
            if (
                shorter.start == longer.start
                and shorter.filed <= longer.filed
                and 80 <= _days_between(shorter.end, end) <= 100
            ):
                return FiledValue(longer.value - shorter.value, (longer, shorter))
    return None


def resolve_filed_statement(
    ticker: str, statement: str, freq: str = "quarterly", curr_date: str | None = None
) -> FiledStatement:
    """Resolve periods and their values from filings public by the cutoff.

    The ticker map is current. A ticker reassigned since a historical analysis
    date resolves to today's holder.
    """
    if not isinstance(statement, str) or statement not in _LINES:
        raise ValueError(f"Unknown SEC EDGAR statement: {statement!r}")
    if not isinstance(freq, str) or freq.lower() not in {"annual", "quarterly"}:
        raise ValueError(f"SEC EDGAR frequency must be annual or quarterly, got {freq!r}")
    cutoff = date.fromisoformat(curr_date).isoformat() if curr_date else None
    annual = freq.lower() == "annual"

    _user_agent()
    canonical = normalize_symbol(ticker)
    day = date.today().isoformat()
    with _CACHE_LOCK:
        entry = _ticker_map(day).get(canonical)
        if entry is None:
            raise NoMarketDataError(ticker, canonical, "not an SEC registrant in the current ticker map")
        cik = entry["cik_str"]
        payload = _company_facts(cik, day) or {}

    lines = _LINES[statement]
    anchor = _ANCHORS[statement]
    anchor_tag = lines[anchor][0]
    tags = {tag for candidates in lines.values() for tag in candidates}
    histories: dict[str, list[FiledFact]] = {tag: [] for tag in tags}
    year_ends = set()
    has_anchor_facts = False
    gaap = payload.get("facts", {}).get("us-gaap", {})
    for fact in _eligible_facts(gaap, tags, annual):
        if fact.tag == anchor_tag:
            has_anchor_facts = True
        if cutoff and fact.filed > cutoff:
            continue
        # A 10-Q can give trailing-twelve-month flows, so use 10-Ks to
        # establish which annual-length spans end at a fiscal year boundary.
        if (
            annual
            and fact.form in _ANNUAL_FORMS
            and fact.start is not None
            and 350 <= _days_between(fact.start, fact.end) <= 380
        ):
            year_ends.add(fact.end)
        if fact.tag in histories:
            histories[fact.tag].append(fact)
    for history in histories.values():
        history.sort(key=_vintage, reverse=True)

    anchor_history = histories[anchor_tag]
    ends = {fact.end for fact in anchor_history}
    if annual:
        ends &= year_ends
    anchor_values = {}
    for end in sorted(ends, reverse=True):
        value = _resolve_value(anchor_history, end, statement, annual)
        if value is not None:
            anchor_values[end] = value
            if len(anchor_values) == (4 if annual else 5):
                break
    if not anchor_values:
        detail = "no 10-K/10-Q US-GAAP facts for the requested statement and frequency"
        if cutoff and has_anchor_facts:
            detail = f"nothing filed on or before {curr_date} for the requested statement and frequency"
        raise NoMarketDataError(ticker, canonical, detail)

    periods = tuple(anchor_values)
    rows = {}
    for line, candidates in lines.items():
        if line == anchor:
            rows[line] = anchor_values
            continue
        values = {}
        for end in periods:
            for tag in candidates:
                value = _resolve_value(histories[tag], end, statement, annual)
                if value is not None:
                    values[end] = value
                    break
        if values:
            rows[line] = values
    return FiledStatement(payload.get("entityName") or entry["title"], cik, periods, rows)


def _format_value(value: float) -> str:
    return str(int(value)) if value == int(value) else str(value)


def _render_statement(ticker: str, statement: str, freq: str, curr_date: str | None) -> str:
    data = resolve_filed_statement(ticker, statement, freq, curr_date)
    out = StringIO()
    out.write(
        f"# {_TITLES[statement]} data for {normalize_symbol(ticker)} ({freq.lower()}) "
        f"from SEC EDGAR filings — {data.entity}, CIK {data.cik:010d}\n"
        "# Units: USD as filed (EPS in USD per share). Blank = not filed under a known tag; "
        "do not infer it.\n"
    )
    if curr_date:
        out.write(
            f"# Point in time: only filings dated on or before {curr_date}, "
            "at the values known then.\n"
        )
    else:
        out.write("# Point in time: latest filings.\n")
    if statement == "cashflow":
        out.write(
            "# Capital Expenditure, Dividends Paid and Repurchase Of Stock are payments: "
            "positive = cash out. Free Cash Flow uses the simplified definition "
            "(OCF − capex), not a company-defined figure.\n"
        )

    derived_spans = {}
    for end in data.periods:
        column = [row[end] for row in data.rows.values() if end in row]
        filings = {
            (source.filed, source.accession, source.form)
            for value in column for source in value.sources
        }
        filing_text = "; ".join(
            f"{form} filed {filed}, accession {accession}"
            for filed, accession, form in sorted(filings, reverse=True)
        )
        out.write(f"# {end}: {filing_text}\n")
        # Name the lines: one column routinely mixes filed and derived values, and
        # an unnamed note would cast a filed operating income as a subtraction.
        spans: dict[str, list[str]] = {}
        for line, row in data.rows.items():
            if end in row and row[end].derived:
                longer, shorter = row[end].sources
                span = f"{longer.start}..{longer.end} minus {shorter.start}..{shorter.end}"
                spans.setdefault(span, []).append(line)
        if spans:
            derived_spans[end] = "; ".join(
                f"{', '.join(names)} = {span}" for span, names in spans.items()
            )
    if derived_spans:
        out.write(
            "# Derived by subtracting year-to-date figures, because no filing states the "
            "standalone quarter for these lines:\n"
        )
        for end, spans in derived_spans.items():
            out.write(f"#   {end}: {spans}\n")

    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(("Line item", "XBRL tag", *data.periods))
    for line, values in data.rows.items():
        tags = dict.fromkeys(value.sources[0].tag for value in values.values())
        cells = [_format_value(values[end].value) if end in values else "" for end in data.periods]
        writer.writerow((line, "; ".join(tags), *cells))
        if statement == "cashflow" and line == "Capital Expenditure":
            ocf = data.rows["Operating Cash Flow"]
            free_cash_flow = [
                _format_value(ocf[end].value - values[end].value)
                if end in ocf and end in values else ""
                for end in data.periods
            ]
            writer.writerow(("Free Cash Flow (simplified: OCF - capex)", "computed", *free_cash_flow))
    return out.getvalue()


def get_income_statement(ticker: str, freq: str = "quarterly", curr_date: str | None = None) -> str:
    return _render_statement(ticker, "income", freq, curr_date)


def get_balance_sheet(ticker: str, freq: str = "quarterly", curr_date: str | None = None) -> str:
    return _render_statement(ticker, "balance", freq, curr_date)


def get_cashflow(ticker: str, freq: str = "quarterly", curr_date: str | None = None) -> str:
    return _render_statement(ticker, "cashflow", freq, curr_date)
