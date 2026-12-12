"""Deterministic numeric consistency checks for assembled markdown reports."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Finding:
    """A numeric inconsistency found in the completed report."""

    kind: str
    summary: str
    detail: str


@dataclass(frozen=True)
class SeriesPoint:
    """A verified statement amount in currency units, with its period and basis."""

    period: str
    basis: str
    value: float


# Keep this deliberately narrow: report snapshots use ordinary decimal numbers,
# and accepting partial or malformed values would make a warning untrustworthy.
_NUMBER = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"

# The trailing guard rejects a digit (so a number is never cut short) and a
# comma that starts a thousands group (so "1,234" is never read as "1"). It must
# NOT reject an ordinary sentence comma: with a blanket `(?![\d,])` the text
# "at $111.52, confirming" failed on the full match, backtracked, and matched
# "111" — which then "conflicted" with the 111.52 stated elsewhere. Every bogus
# warning on the 2026-08-06 INTC report came from that self-inflicted mismatch.
_NUMBER_RE = re.compile(rf"(?<![\d,])({_NUMBER})(?!\d|,\d{{3}})")


def _parse_number(value: str) -> float | None:
    """Parse the report's supported decimal notation, or return ``None``."""
    if not re.fullmatch(_NUMBER, value):
        return None
    try:
        return float(value.replace(",", ""))
    except (TypeError, ValueError, OverflowError):
        return None


# Financial prose writes a negative amount as "-$2.54B", putting the currency
# symbol between the sign and the digits. The number pattern only accepts a sign
# glued to the digits, so such a value parsed as +2.54 — and a free cash flow of
# -2.54 stopped matching the same figure quoted elsewhere. Requiring the
# currency mark keeps this away from ordinary hyphens like "1-1.5x ATR".
_DETACHED_MINUS_RE = re.compile(r"[-−–]\s*[$¥€£]\s*$")


def _apply_detached_sign(value: float, prefix: str) -> float:
    """Negate ``value`` when the text before it carries a detached minus sign."""
    return -abs(value) if _DETACHED_MINUS_RE.search(prefix) else value


def _display_number(value: float) -> str:
    """Use a compact, stable display form in reader-facing evidence."""
    return f"{value:.2f}".rstrip("0").rstrip(".")


def _within_rounding_tolerance(stated: float, computed: float) -> bool:
    return abs(stated - computed) <= max(0.05, 0.005 * abs(computed))


def _arithmetic_finding(
    stated: float,
    computed: float,
    left: float,
    right: float,
    suffix: str,
    expression: str,
) -> Finding | None:
    if _within_rounding_tolerance(stated, computed):
        return None
    stated_text = f"{stated:.2f}{suffix}"
    computed_text = f"{computed:.2f}{suffix}"
    difference = abs(stated - computed)
    unit = "percentage points" if suffix == "%" else "multiple units"
    return Finding(
        kind="arithmetic",
        summary=f"Stated {stated_text} but {expression} = {computed_text}",
        detail=(
            f"Operands: {_display_number(left)} and {_display_number(right)}. "
            f"Stated value: {stated_text}; computed value: {computed_text}. "
            f"Difference: {difference:.2f} {unit}."
        ),
    )


def _division_findings(markdown: str) -> list[Finding]:
    """Recompute copied ratio forms, catching mangled operating-margin prose."""
    findings: list[Finding] = []
    number = _NUMBER
    patterns = (
        # The order matters: the percent-change form must not be treated as a
        # plain division, because its "- 1" is the difference between growth
        # and a level ratio.
        (
            re.compile(
                rf"(?<![\d,])(?P<stated>{number})%(?![\d,])\s*"
                rf"\(\s*=\s*(?P<left>{number})\s*/\s*(?P<right>{number})\s*-\s*1\s*\)"
            ),
            "%",
            True,
        ),
        (
            re.compile(
                rf"(?<![\d,])(?P<stated>{number})%(?![\d,])\s*"
                rf"\(\s*=\s*(?P<multiple>{number})\s*[xX]\s*\)"
            ),
            "%",
            None,
        ),
        (
            re.compile(
                rf"(?<![\d,])(?P<stated>{number})%(?![\d,])\s*"
                rf"\(\s*(?P<left>{number})\s*/\s*(?P<right>{number})\s*\)"
            ),
            "%",
            False,
        ),
        (
            re.compile(
                rf"(?<![\d,])(?P<stated>{number})\s*[xX](?![\w])\s*"
                rf"\(\s*(?P<left>{number})\s*/\s*(?P<right>{number})\s*\)"
            ),
            "x",
            False,
        ),
        (
            re.compile(
                rf"(?<![\d,])(?P<left>{number})\s*/\s*(?P<right>{number})\s*=\s*"
                rf"(?P<stated>{number})(?P<suffix>%|[xX])(?![\w])"
            ),
            "generic",
            False,
        ),
    )

    for pattern, suffix, is_percent_change in patterns:
        for match in pattern.finditer(markdown):
            stated = _parse_number(match.group("stated"))
            if stated is None:
                continue

            if suffix == "%" and is_percent_change is None:
                multiple = _parse_number(match.group("multiple"))
                if multiple is None:
                    continue
                finding = _arithmetic_finding(
                    stated,
                    multiple * 100,
                    multiple,
                    1,
                    "%",
                    f"{_display_number(multiple)}x × 100",
                )
            else:
                left = _parse_number(match.group("left"))
                right = _parse_number(match.group("right"))
                if left is None or right is None or right == 0:
                    continue
                actual_suffix = match.group("suffix") if suffix == "generic" else suffix
                computed = left / right
                if actual_suffix == "%":
                    computed = (computed - 1) * 100 if is_percent_change else computed * 100
                expression = f"{_display_number(left)} / {_display_number(right)}"
                if is_percent_change:
                    expression += " - 1"
                finding = _arithmetic_finding(
                    stated, computed, left, right, actual_suffix, expression
                )
            if finding is not None:
                findings.append(finding)
    return findings


_METRIC_ALIASES: dict[str, tuple[str, ...]] = {
    "sma50": (
        r"\b50[- ]?day\s+(?:SMA|MA|moving average)\b",
        r"50\s*日\s*(?:SMA|均線|均线|均价|均價|移動平均|移动平均)",
    ),
    "sma200": (
        r"\b200[- ]?day\s+(?:SMA|MA|moving average)\b",
        r"200\s*日\s*(?:SMA|均線|均线|均价|均價|移動平均|移动平均)",
    ),
    "atr": (r"\bATR\b", r"平均真實波幅", r"平均真实波幅"),
    "debt_to_equity": (r"\bdebt[- ]?to[- ]?equity\b", r"債務權益比", r"负债权益比", r"債務股本比"),
    "current_ratio": (r"\bcurrent ratio\b", r"流動比率", r"流动比率"),
    "week52_high": (r"\b52[- ]?week high\b", r"52\s*週\s*高", r"52\s*周\s*高"),
    "week52_low": (r"\b52[- ]?week low\b", r"52\s*週\s*低", r"52\s*周\s*低"),
}

# Metrics that legitimately carry one value per period. They must stay out of
# the conflict check — a report listing five quarters of operating cash flow is
# not contradicting itself — but they are exactly what the cross-label check
# needs, so they are collected separately.
_SERIES_ALIASES: dict[str, tuple[str, ...]] = {
    "ocf": (
        r"\boperating cash flow\b", r"\bOCF\b",
        r"(?:經營|经营|營運|营运)(?:活動|活动)?現金流", r"(?:經營|经营|營運|营运)(?:活动)?现金流",
    ),
    "fcf": (
        r"\bfree cash flow\b", r"\bFCF\b", r"自由現金流", r"自由现金流",
    ),
}

# Pairs that must never carry the same number, and what confusing them means.
_CROSSLABEL_PAIRS: tuple[tuple[str, str, str], ...] = (
    (
        "ocf", "fcf",
        "Operating and free cash flow differ by capital expenditure. The same figure "
        "appearing under both labels means one of them was read out of the wrong column.",
    ),
)
_RATIO_METRICS = {"debt_to_equity", "current_ratio"}

# How far two statements of one metric may diverge before it is a conflict,
# as a fraction of the smaller value.
#
# Moving averages and 52-week extremes get a tight bound on purpose. The defect
# this check exists for — a 50-day average given as 514.33 in one section and
# 512.95 in another, because two vendors computed it on different bases — is a
# 0.27% spread. A 1% bound would sail straight past it. Ratios and EPS get the
# looser bound: they are routinely quoted rounded in prose, and flagging that
# would train the reader to skip the whole block.
_DEFAULT_TOLERANCE = 0.01
_METRIC_TOLERANCE: dict[str, float] = {
    "sma50": 0.0015,
    "sma200": 0.0015,
    "week52_high": 0.0015,
    "week52_low": 0.0015,
}

# Markers that mean "this number is not the metric's value in its own units".
# A price level is quoted in currency, never as a multiple or a percentage:
# "ATR 的 1.5 倍" is a multiplier and "ATR of 8.2%" is ATR expressed as a share
# of price. Counting either as a reading conflicts it with the real 8.32.
_MULTIPLE_MARKERS = frozenset({"x", "X", "倍"})
_NON_PRICE_MARKERS = _MULTIPLE_MARKERS | {"%"}

# What a verified ratio must be multiplied by to be read in a statement's own
# convention. A ratio is honestly written two ways — "6.01%" and "0.0601x" are
# the same leverage — so one number cannot adjudicate both, and the marker is
# what says which is meant. The verified figure is the dimensionless ratio;
# comparing it unscaled against every reading would report one of the two
# correct forms as a contradiction on any report stating both, which the
# fundamentals snapshot itself does: "| Total debt / equity | 6.01% (= 0.0601x)".
_RATIO_MARKER_SCALE: dict[str, float] = {"%": 100.0, "x": 1.0, "X": 1.0, "倍": 1.0}

_CURRENCY_MAGNITUDES = {
    "billion": 1e9, "bn": 1e9, "b": 1e9, "十億": 1e9, "十亿": 1e9,
    "million": 1e6, "mn": 1e6, "mm": 1e6, "m": 1e6, "百萬": 1e6, "百万": 1e6,
    "thousand": 1e3, "k": 1e3,
    "億": 1e8, "亿": 1e8,
    "萬": 1e4, "万": 1e4,
}
_CURRENCY_SUFFIX_RE = re.compile(
    r"[^\S\n]*(?P<unit>(?ai:billion|million|thousand|bn|mn|mm|b|m|k)(?![A-Za-z])"
    r"|十億|十亿|百萬|百万|億|亿|萬|万)"
)
_MARKER_RE = re.compile(r"\s*(%|[xX]|倍)")
_APPROXIMATION_RE = re.compile(
    r"約|约|\b(?:about|approximately|approx\.?|around|circa|ca\.)\b|[~≈∼]", re.IGNORECASE
)


def _currency_magnitude(text: str, start: int) -> tuple[float | None, str]:
    """Read a currency scale and keep the suffix as written, including any space."""
    match = _CURRENCY_SUFFIX_RE.match(text, start)
    if match is None:
        return None, ""
    return _CURRENCY_MAGNITUDES[match["unit"].lower()], match.group()


@dataclass(frozen=True)
class _MetricValue:
    value: float
    display: str
    marker: str | None
    approximate: bool
    magnitude: float | None = None
    suffix: str = ""
    series_only: bool = False


# What may legitimately sit between a metric's label and its value: table
# pipes, colons, brackets, currency marks, an emphasis marker, a short
# parenthesised qualifier such as "(MRQ)", and a linking word. Anything else
# means the number belongs to a different clause — "debt-to-equity ratio,
# undertaking a $100B capital programme" is prose about capex, not a reading of
# leverage, and reading it as one is how the linter invented a 49-vs-100
# conflict on a report that had none.
_BIND_PUNCT = r"[\s|:：=＝\-–—*_`\"'“”$¥€£~≈()（）\[\]【】]"
_BIND_QUALIFIER = r"(?:\([A-Za-z0-9 .%/]{1,10}\)|（[^）]{1,10}）)"
_BIND_WORD = r"(?:of|is|at|was|are|were|to|stands?|currently|now|reads?|為|为|是|達|达|約|约)"
_BINDER_RE = re.compile(
    rf"^(?:{_BIND_PUNCT}|{_BIND_QUALIFIER}|{_BIND_WORD})*$", re.IGNORECASE
)
# A cash-flow figure in prose is often reached through a verb — "operating cash
# flow surged to $7.01 billion" — which the general binder rightly refuses. The
# series binder accepts those verbs, but only for adjudication: a reading bound
# this way is marked ``series_only`` and never joins the self-consistency
# cross-label check, whose false-positive budget was set on the strict binder.
# Adjudication can afford the wider net because it only speaks on a positive
# identification against the snapshot, never on a number matching nothing.
_SERIES_BINDER_RE = re.compile(
    rf"^(?:{_BIND_PUNCT}|{_BIND_QUALIFIER}|{_BIND_WORD}"
    r"|\b(?:surged|rose|fell|jumped|grew|dropped|turned)\s+to\b)*$",
    re.IGNORECASE,
)
# A value never sits this far from its label; beyond it we are reading prose.
_MAX_BIND_CHARS = 24


# An indicator's period sits in brackets right after its name: "ATR (14)",
# "RSI (14)", "MACD (12, 26, 9)". Those are parameters, and reading 14 as an ATR
# of 14 dollars conflicts it with the real 8.09. A value in brackets carries a
# decimal or a currency mark ("SMA ($110.60)"), so requiring bare integers keeps
# the two apart; a genuinely round value is skipped rather than misread, which
# loses a reading instead of inventing a conflict.
_PARAMETER_GROUP_RE = re.compile(r"^\s*\(\s*\d{1,3}(?:\s*,\s*\d{1,3})*\s*\)")


def _skip_parameter_group(nearby: str) -> str:
    """Drop a leading indicator-period group so the value after it is found."""
    match = _PARAMETER_GROUP_RE.match(nearby)
    return nearby[match.end() :] if match else nearby


def _is_bound_to_label(gap: str) -> bool:
    """True when only binder text separates a metric's label from a number."""
    return len(gap) <= _MAX_BIND_CHARS and _BINDER_RE.match(gap) is not None


def _is_part_of_a_metric_name(text: str) -> bool:
    """True when ``text`` starts with a number that is part of a metric's name.

    Metric names embed periods ("200 日均價", "52-week high"), so a naive
    "first number after the alias" read can pick up the *next* metric's label
    instead of this one's value.
    """
    return any(
        re.match(alias, text, flags=re.IGNORECASE)
        for aliases in _METRIC_ALIASES.values()
        for alias in aliases
    )


# Two numbers joined by a slash or by "vs" are a pair whose sides cannot be told
# apart positionally.
_PAIR_JOINERS = (r"/", r"vs\.?", r"versus")
_PAIR_AFTER_RE = re.compile(rf"^(?:{'|'.join(_PAIR_JOINERS)})\s*", re.IGNORECASE)
_PAIR_BEFORE_RE = re.compile(rf"(?:{'|'.join(_PAIR_JOINERS)})\s*$", re.IGNORECASE)


def _is_ambiguous_pair(nearby: str, number_match: re.Match) -> bool:
    """True when the number is one side of a joined pair of numbers.

    "50日/200日均價 | 512.95/313.16" packs two metrics into one cell, and
    "50-day SMA ($99.43 vs $110.60)" compares the price against the average —
    the number nearest the label is the *comparand*, not the metric. Positional
    extraction cannot say which side is which, so the honest move is to use
    neither rather than guess and report a phantom conflict.
    """
    before = nearby[: number_match.start()].rstrip()
    after = nearby[number_match.end() :].lstrip()
    if _PAIR_BEFORE_RE.search(before):
        return True
    joined = _PAIR_AFTER_RE.match(after)
    if joined is None:
        return False
    remainder = after[joined.end() :].lstrip("$¥€£ ")
    return _NUMBER_RE.match(remainder) is not None


def _metric_values(
    markdown: str, table: dict[str, tuple[str, ...]] | None = None
) -> dict[str, list[_MetricValue]]:
    table = _METRIC_ALIASES if table is None else table
    values: dict[str, list[_MetricValue]] = {metric: [] for metric in table}
    for metric, aliases in table.items():
        for alias in aliases:
            for match in re.finditer(alias, markdown, flags=re.IGNORECASE):
                # The next 40 characters are intentionally local to the alias:
                # it supports markdown table cells without letting a later field
                # accidentally become this metric's value.
                # Stop at the end of the line. A metric's value always sits on
                # the same line as its label, in prose and in table rows alike.
                # Reading across a newline made "…在50日均线附近\n2. 高波动性…"
                # contribute the list marker 2 as a 50-day average.
                window = markdown[match.end() : match.end() + 40].split("\n", 1)[0]
                nearby = _skip_parameter_group(window)
                number_match = _NUMBER_RE.search(nearby)
                if number_match is None:
                    continue
                parsed = _parse_number(number_match.group(1))
                if parsed is None:
                    continue
                prefix = nearby[: number_match.start()]
                parsed = _apply_detached_sign(parsed, prefix)
                series_only = not _is_bound_to_label(prefix)
                if series_only and (
                    metric not in _SERIES_ALIASES
                    or len(prefix) > _MAX_BIND_CHARS
                    or _SERIES_BINDER_RE.fullmatch(prefix) is None
                ):
                    # The label is mentioned, but this number belongs to another
                    # clause. Reading it as the metric's value is what produced
                    # phantom conflicts on prose-heavy reports.
                    continue
                if _is_part_of_a_metric_name(nearby[number_match.start() :]):
                    # "，但远高于200日均价" after a 50-day alias: the 200 is the next
                    # metric's name, not this metric's value. Reading it as one
                    # put "200" in the list of 50-day averages.
                    continue
                if _is_ambiguous_pair(nearby, number_match):
                    # A combined cell — "50日/200日均價 | 512.95/313.16" — carries
                    # two metrics' values in one field. Which number belongs to
                    # which is not recoverable positionally, so take neither.
                    continue
                marker_match = _MARKER_RE.match(nearby, number_match.end())
                marker = marker_match.group(1) if marker_match else None
                suffix_start = match.end() + len(window) - len(nearby) + number_match.end()
                magnitude, suffix = (
                    _currency_magnitude(markdown, suffix_start) if marker is None else (None, "")
                )
                values[metric].append(
                    _MetricValue(
                        parsed, number_match.group(1), marker,
                        bool(_APPROXIMATION_RE.search(prefix)), magnitude, suffix, series_only,
                    )
                )
    return values


def _distinct_values(values: list[_MetricValue]) -> list[_MetricValue]:
    distinct: dict[float, _MetricValue] = {}
    for value in values:
        distinct.setdefault(value.value, value)
    return [distinct[number] for number in sorted(distinct)]


def _states_verified(stated: _MetricValue, verified: float, metric: str) -> bool:
    """True when a statement is a faithful reading of the verified figure.

    Two ways to be faithful, because either alone gets a real case wrong. A
    writer who put no decimals is claiming precision to the unit, so an ATR
    verified at 8.09 written "8" is exact at the precision offered — but the
    relative bound alone calls that a 1.1% error and reports it. Conversely a
    50-day average written "110.59" against a verified 110.60 is a cent out at
    the precision offered, which the last-place rule alone would report; the
    relative bound is what recognises it as the same figure.

    What passes neither is the case this exists for: a level stated as 99.43
    when the source says 110.60.
    """
    difference = abs(stated.value - verified)
    decimals = len(stated.display.partition(".")[2])
    if difference <= 0.5 * 10 ** -decimals:
        return True
    tolerance = _METRIC_TOLERANCE.get(metric, _DEFAULT_TOLERANCE)
    return difference <= tolerance * abs(verified)


def _contradiction_findings(
    metric: str, stated: list[_MetricValue], verified: float, *, convention: str = ""
) -> list[Finding]:
    """Findings for statements that disagree with the run's own source data.

    Stronger than the spread check in two ways. It names which value is wrong
    instead of reporting that two exist, and it catches a single wrong figure —
    a report that states one incorrect 50-day average, consistently, has no
    spread to detect and passes the other check untouched.

    ``convention`` names the units both sides are being compared in, for metrics
    that have more than one honest form. Without it a reader sees "stated as
    0.5, verified 6.01" and cannot tell that one is a percent reading and the
    other the figure it was checked against.
    """
    contradicting = [v for v in stated if not _states_verified(v, verified, metric)]
    if not contradicting:
        return []

    named = f"{metric} ({convention} form)" if convention else metric
    furthest = max(contradicting, key=lambda value: abs(value.value - verified))
    rendered = ", ".join(value.display for value in _distinct_values(contradicting))
    return [
        Finding(
            kind="contradiction",
            summary=(
                f"{named} is stated as {furthest.display}, but the verified "
                f"value is {_display_number(verified)}"
            ),
            detail=(
                f"Verified {named}: {_display_number(verified)}. Contradicting "
                f"statements: {rendered}. Statements that read the verified "
                f"figure faithfully, rounding included, are not listed."
            ),
        )
    ]


def _ratio_contradiction_findings(
    metric: str, stated: list[_MetricValue], verified: float
) -> list[Finding]:
    """Adjudicate a ratio in whichever convention each statement was written in.

    ``verified`` is the dimensionless ratio. A reading marked "%" is compared
    against it scaled by 100 and a reading marked "x" against it as it stands,
    so a report that states both forms — as the snapshot it came from does —
    has both confirmed rather than one of them reported as wrong.

    An unmarked number is left to the spread check. Whether a bare "6.01"
    against a verified 0.0601 is the 100x unit error this codebase has already
    shipped once, or a writer omitting a percent sign, is not recoverable from
    the text. A ``contradiction`` names one value as wrong, and asserting that
    on a coin flip would spend the credibility the check exists to have; the
    weaker finding that says two readings disagree is the honest one here.
    """
    marked = [value for value in stated if value.marker in _RATIO_MARKER_SCALE]
    findings: list[Finding] = []
    for scale in sorted({_RATIO_MARKER_SCALE[value.marker] for value in marked}):
        group = [value for value in marked if _RATIO_MARKER_SCALE[value.marker] == scale]
        findings += _contradiction_findings(
            metric,
            group,
            verified * scale,
            convention="percent" if scale != 1.0 else "multiple",
        )

    bare = [value for value in stated if value.marker not in _RATIO_MARKER_SCALE]
    return findings + _spread_findings(metric, _distinct_values(bare))


def _spread_findings(metric: str, distinct: list[_MetricValue]) -> list[Finding]:
    """Findings for a metric carrying two values, with no source to adjudicate.

    All this can say is that the report disagrees with itself. Which value is
    right is not recoverable from the text, so neither is asserted.
    """
    if len(distinct) < 2:
        return []
    smallest, largest = distinct[0].value, distinct[-1].value
    spread = largest - smallest
    tolerance = _METRIC_TOLERANCE.get(metric, _DEFAULT_TOLERANCE)
    # These are normally positive market figures.  Treat a zero base
    # conservatively so it cannot cause division by zero in a failed
    # report, while preserving the relative rule otherwise.
    conflicts = spread > 0 if smallest == 0 else spread > tolerance * abs(smallest)
    if not conflicts:
        return []
    rendered_values = ", ".join(value.display for value in distinct)
    return [
        Finding(
            kind="conflict",
            summary=(
                f"{metric} is stated as both {_display_number(smallest)} "
                f"and {_display_number(largest)}"
            ),
            detail=f"Distinct values found for {metric}: {rendered_values}.",
        )
    ]


def _metric_findings(
    markdown: str, verified: Mapping[str, float] | None = None
) -> list[Finding]:
    verified = verified or {}
    findings: list[Finding] = []
    for metric, occurrences in _metric_values(markdown).items():
        # A price level is quoted in currency, so a number next to one of these
        # aliases carrying a multiple or percent marker is describing something
        # else ("1.5x ATR", "ATR of 8.2%") rather than reading the metric.
        if metric not in _RATIO_METRICS:
            occurrences = [v for v in occurrences if v.marker not in _NON_PRICE_MARKERS]

        # An explicit hedge ("約 514", "approximately 514") is the writer saying
        # the figure is deliberately rounded. Such a value neither proves a
        # conflict nor excuses one, so it sits out the comparison entirely.
        # Letting it widen the tolerance instead meant one hedged mention
        # anywhere in the report silenced the check for every precise one.
        stated = [v for v in occurrences if not v.approximate]
        verified_value = verified.get(metric)
        if verified_value is None:
            findings += _spread_findings(metric, _distinct_values(stated))
        elif metric in _RATIO_METRICS:
            # A ratio carries its convention in its marker, so it is adjudicated
            # per convention rather than against one number (see below).
            findings += _ratio_contradiction_findings(metric, stated, verified_value)
        else:
            # Adjudication replaces the spread check rather than joining it: a
            # rounding and its precise twin would otherwise be reported as a
            # conflict by one check while the other confirms both against the
            # source, and two findings disagreeing about one figure is worse
            # than either alone.
            findings += _contradiction_findings(metric, stated, verified_value)

        if metric not in _RATIO_METRICS:
            continue
        percents = [value for value in occurrences if value.marker == "%"]
        multiples = [value for value in occurrences if value.marker in {"x", "X", "倍"}]
        def uses_same_number(percent: _MetricValue, multiple: _MetricValue) -> bool:
            scale = max(abs(percent.value), abs(multiple.value))
            return percent.value == multiple.value if scale == 0 else abs(percent.value - multiple.value) <= 0.01 * scale

        if any(uses_same_number(percent, multiple) for percent in percents for multiple in multiples):
            percent_values = ", ".join(value.display + "%" for value in percents)
            multiple_values = ", ".join(
                value.display + ("倍" if value.marker == "倍" else "x") for value in multiples
            )
            findings.append(
                Finding(
                    kind="unit",
                    summary=f"{metric} is stated as both a percent and a multiple",
                    detail=(
                        f"Percent form: {percent_values}; multiple form: {multiple_values}. "
                        "The numerically matching values use incompatible units."
                    ),
                )
            )
    return findings


def _table_series_values(markdown: str) -> dict[str, list[_MetricValue]]:
    """Read series values out of markdown tables by column, not by adjacency.

    A table says what a number is through its header, which sits on a different
    line — so the same-line rule that keeps prose extraction honest makes tables
    invisible. That matters here: the column *is* the label, and reading a value
    from the wrong one is the defect this check exists to find.
    """
    found: dict[str, list[_MetricValue]] = {metric: [] for metric in _SERIES_ALIASES}
    rows = markdown.split("\n")
    index = 0
    while index < len(rows):
        if not rows[index].lstrip().startswith("|"):
            index += 1
            continue
        block = []
        while index < len(rows) and rows[index].lstrip().startswith("|"):
            block.append(rows[index])
            index += 1
        if len(block) < 3:
            continue
        header = [cell.strip() for cell in block[0].strip().strip("|").split("|")]
        columns: dict[int, str] = {}
        for position, cell in enumerate(header):
            for metric, aliases in _SERIES_ALIASES.items():
                if any(re.search(alias, cell, flags=re.IGNORECASE) for alias in aliases):
                    columns[position] = metric
                    break
        if not columns:
            continue
        for line in block[2:]:  # skip the |---| separator
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            for position, metric in columns.items():
                if position >= len(cells):
                    continue
                cell = cells[position]
                match = _NUMBER_RE.search(cell)
                if match is None:
                    continue
                parsed = _parse_number(match.group(1))
                if parsed is None:
                    continue
                prefix = cell[: match.start()]
                parsed = _apply_detached_sign(parsed, prefix)
                marker_match = _MARKER_RE.match(cell, match.end())
                marker = marker_match.group(1) if marker_match else None
                magnitude, suffix = (
                    _currency_magnitude(cell, match.end()) if marker is None else (None, "")
                )
                found[metric].append(
                    _MetricValue(
                        parsed, match.group(1), marker,
                        bool(_APPROXIMATION_RE.search(prefix)), magnitude, suffix,
                    )
                )
    return found


_SERIES_NAMES = {"ocf": "operating cash flow", "fcf": "simplified FCF"}


def _matched_series_point(
    reading: _MetricValue, points: Sequence[SeriesPoint]
) -> SeriesPoint | None:
    """Identify a stated amount at the writer's precision or within 0.5%."""
    if reading.marker is not None or reading.magnitude is None or reading.approximate or not reading.value:
        return None
    amount = reading.value * reading.magnitude
    if not isfinite(amount):
        return None
    decimals = len(reading.display.partition(".")[2])
    rounding = 0.5 * 10 ** -decimals * reading.magnitude
    matches = (
        point for point in points
        if abs(amount - point.value) <= max(rounding, 0.005 * abs(point.value))
    )
    return max(
        matches,
        key=lambda point: (-abs(amount - point.value), point.period, point.basis == "quarter"),
        default=None,
    )


def _series_contradiction(
    label: str,
    reading: _MetricValue,
    other_label: str,
    match: SeriesPoint,
    own_series: Sequence[SeriesPoint],
    explanation: str,
) -> Finding:
    period_name = "quarter" if match.basis == "quarter" else "fiscal year"
    period = f"{period_name} ending {match.period}"
    signed_display = reading.display
    if reading.value < 0 and not signed_display.startswith("-"):
        signed_display = f"-{signed_display}"
    own_point = next(
        (point for point in own_series if (point.period, point.basis) == (match.period, match.basis)),
        None,
    )
    own_name = _SERIES_NAMES[label]
    own_detail = (
        f"Verified {own_name} for that {period_name}: {own_point.value / 1e6:,.0f}M."
        if own_point is not None
        else f"No verified {own_name} figure exists for that {period_name}."
    )
    other_name = _SERIES_NAMES[other_label]
    return Finding(
        kind="contradiction",
        summary=(
            f"{label.upper()} is stated as {signed_display}{reading.suffix}, "
            f"but that is the verified {other_name} for the {period}"
        ),
        detail=f"Verified {other_name}, {period}: {match.value / 1e6:,.0f}M. {own_detail} {explanation}",
    )


def _crosslabel_findings(
    markdown: str, verified_series: Mapping[str, Sequence[SeriesPoint]] | None = None
) -> list[Finding]:
    """Flag one number carried under two labels that cannot share a value.

    The 2026-08-06 INTC report tabled Q1 correctly — operating cash flow 1.10B,
    free cash flow -2.54B — and then the bear quoted -2.54B as *operating* cash
    flow, the research manager repeated it, and the portfolio manager published
    it as a "verified" figure. It was verified; it was simply the wrong column.
    Neither the arithmetic check nor the conflict check can see this, because no
    single number is wrong — the error is which name it was given.
    """
    findings: list[Finding] = []
    values = _metric_values(markdown, _SERIES_ALIASES)
    for metric, extra in _table_series_values(markdown).items():
        values.setdefault(metric, []).extend(extra)
    for left, right, explanation in _CROSSLABEL_PAIRS:
        resolved: set[tuple[str, _MetricValue]] = set()
        if verified_series and verified_series.get(left) and verified_series.get(right):
            reported: set[tuple[str, SeriesPoint]] = set()
            for label, other_label in ((left, right), (right, left)):
                own_series = verified_series[label]
                other_series = verified_series[other_label]
                for reading in values[label]:
                    if _matched_series_point(reading, own_series) is not None:
                        resolved.add((label, reading))
                        continue
                    match = _matched_series_point(reading, other_series)
                    if match is None:
                        continue
                    resolved.add((label, reading))
                    if (label, match) not in reported:
                        reported.add((label, match))
                        findings.append(_series_contradiction(
                            label, reading, other_label, match, own_series,
                            explanation.split(". ", 1)[0] + ".",
                        ))
        left_values = [
            v for v in values[left] if v.value and not v.series_only and (left, v) not in resolved
        ]
        right_values = [
            v for v in values[right] if v.value and not v.series_only and (right, v) not in resolved
        ]
        shared: dict[float, tuple[_MetricValue, _MetricValue]] = {}
        for a in left_values:
            for b in right_values:
                scale = max(abs(a.value), abs(b.value))
                if scale and abs(a.value - b.value) <= 0.005 * scale:
                    shared.setdefault(a.value, (a, b))
        for value, (a, _b) in sorted(shared.items()):
            findings.append(
                Finding(
                    kind="crosslabel",
                    summary=(
                        f"{_display_number(value)} appears as both {left.upper()} "
                        f"and {right.upper()}"
                    ),
                    detail=(
                        f"The value {a.display} is labelled {left.upper()} in one place and "
                        f"{right.upper()} in another. {explanation}"
                    ),
                )
            )
    return findings


_WARNING_HEADING = "## ⚠️ Numeric consistency warnings"


def _strip_existing_warnings(markdown: str) -> str:
    """Remove a warning block this module previously inserted.

    In the normal write path the lint runs on the assembled body, before any
    block exists. But re-linting a saved report feeds the block's own evidence
    line — "Distinct values found for atr: 8, 8.2, 8.32." — back in as three
    more readings of ATR, so the linter reports a conflict it created itself.
    """
    if _WARNING_HEADING not in markdown:
        return markdown
    kept, skipping = [], False
    for line in markdown.split("\n"):
        if _WARNING_HEADING in line and line.lstrip().startswith(">"):
            skipping = True
            continue
        if skipping:
            if line.lstrip().startswith(">") or not line.strip():
                continue
            skipping = False
        kept.append(line)
    return "\n".join(kept)


def lint_report(
    markdown: str, *,
    verified: Mapping[str, float] | None = None,
    verified_series: Mapping[str, Sequence[SeriesPoint]] | None = None,
) -> list[Finding]:
    """Return numeric findings without ever allowing linting to fail a report save.

    ``verified`` maps a metric key to the figure the run's own source data
    settled on. Where one is supplied the check adjudicates against it and can
    name the wrong value; where it is absent — an older run, a metric no
    snapshot covers, a vendor that did not answer — the report remains its own
    only reference and the check falls back to reporting disagreement.

    ``verified_series`` maps each cash-flow label to the snapshot's period
    amounts. A series can identify a swapped label when a value matches the
    other label's series and has no match under its own.
    """
    try:
        if not isinstance(markdown, str):
            return []
        if not isinstance(verified, Mapping):
            verified = None
        if not isinstance(verified_series, Mapping):
            verified_series = None
        markdown = _strip_existing_warnings(markdown)
        return (
            _division_findings(markdown)
            + _metric_findings(markdown, verified)
            + _crosslabel_findings(markdown, verified_series)
        )
    except Exception:
        return []


def render_warning_block(findings: list[Finding]) -> str:
    """Render findings as the prominent warning block for the consolidated report."""
    if not findings:
        return ""
    # A contradiction leads: it is the only kind that names which value is wrong
    # rather than reporting that two exist, so it is the one a reader can act on
    # without opening the source.
    severity = {"contradiction": 0, "arithmetic": 1, "unit": 2, "crosslabel": 3, "conflict": 4}
    ordered = sorted(findings, key=lambda finding: severity.get(finding.kind, len(severity)))
    lines = [
        "> ## ⚠️ Numeric consistency warnings",
        ">",
        "> These were found by a deterministic pass over the finished report. A",
        "> [contradiction] disagrees with the verified source data for this run, which",
        "> names the correct value; every other kind is the report failing to reconcile",
        "> with itself. Verify before acting on any conclusion that depends on them.",
    ]
    for finding in ordered:
        lines.extend(
            [
                ">",
                f"> **[{finding.kind}] {finding.summary}**",
                f"> {finding.detail}",
            ]
        )
    return "\n".join(lines)
