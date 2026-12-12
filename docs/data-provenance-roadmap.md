# Where the verified data goes next

Mostly a plan, not a record. [`architecture.md`](architecture.md) describes what
runs today; this describes three pieces of work, why they are ordered the way
they are, and — for each — what it can honestly deliver versus what it cannot.

**Stage 1 has since landed, 1a and 1b both, and so has stage 2's fetch layer.**
They are kept here in full rather than deleted, because the reasoning behind
their boundaries is what the later stages inherit, and because each records what
the plan predicted wrongly. Using the filings to adjudicate the vendor, and all
of stage 3, are still unbuilt.

The three gates now catch a wrong number in a finished report by comparing the
report against the run's own market snapshot. The work below extends that
reference in three directions: to the fundamentals figures the market block does
not cover, to a primary source that can adjudicate the vendor itself, and to the
news text a relayed figure came from.

## The shape of the problem

Gate 3 gained real adjudication when the market snapshot became readable back
out of its own rendered block. That was possible because of how the market path
is built, not because market figures are inherently more checkable:

```python
_LEVEL_LINES: tuple[tuple[str, str], ...] = (
    ("Last close", "close"),
    ("ATR (daily volatility)", "atr"),
    ...
)
```

One table of `(label, field)` pairs drives both `render_trade_reference_block`
and `parse_trade_reference_block`, and `TradeReference` is a frozen dataclass. A
level cannot be added to the block without the parser seeing it, and reading the
block back is exact rather than a guess at prose.

`fundamentals_validator.py` is built the opposite way. Every section is an
`_append_*_section(lines: list[str], ...)` that computes a value and formats it
in the same breath:

```python
def _margin_pct(numerator: float | None, denominator: float | None) -> float | None:
    ratio = safe_ratio(numerator, denominator)
    return None if ratio is None else ratio * 100
```

The float exists. It is rendered into a table cell, and then it is gone. Nothing
downstream — not the linter, not a consumer reading the report off disk — can
recover it except by parsing prose, which
`verified_evidence.verified_figures_from_state` declines to do for a stated
reason: the snapshot's shape depends on whichever statements a vendor returned,
and guessing figures out of it would put invented authority behind a warning.

So the constraint is not that fundamentals are unverifiable. It is that the
numbers are discarded at the moment they are formatted.

**What that costs, concretely.** The linter knows nine metrics. Five come from
the market block and are adjudicated against source. The remaining four —
`debt_to_equity`, `current_ratio`, `ocf`, `fcf` — are the ones with the worst
history in shipped reports:

| Metric | What went wrong | What caught it |
|---|---|---|
| `debt_to_equity` | 6.01 read as a ratio, not 6.01% — a 100× unit error that inverted the balance-sheet conclusion | A human reading the report |
| `ocf` / `fcf` | One figure quoted under both labels by three agents in turn, the last calling it verified | A human reading the report |

Both still get only the spread check, which compares the report against itself.
A figure that is wrong but stated consistently passes it untouched.

## Stage 1 — Retain the figures the snapshot already computes

The seam is smaller than it looks. `lint_report` is already metric-agnostic:

```python
def lint_report(markdown: str, *, verified: Mapping[str, float] | None = None) -> list[Finding]:
```

`_metric_findings` routes each metric to `_contradiction_findings` when a
verified figure exists and to `_spread_findings` when it does not. **Adding a
metric requires no change to the linter.** The only reason fundamentals figures
never arrive is that `verified_figures_from_state` returns
`parse_trade_reference_block(market)` and nothing else.

### 1a — Scalar metrics *(landed)*

Give the snapshot a typed record alongside its rendered block, following the
market path's pattern: one shared field table, a frozen dataclass, render and
access driven by the same source.

| Where | Change |
|---|---|
| `dataflows/fundamentals_validator.py` | A `FundamentalFacts` record; `_append_balance_section` returns the ratios it computed rather than only formatting them |
| `agents/utils/verified_evidence.py` | `resolve_verified_evidence` returns a `VerifiedEvidence` record carrying the figures beside the two blocks |
| `agents/utils/agent_states.py` | A `verified_fundamentals_figures` key beside the two existing block keys |
| `graph/trading_graph.py` | Store it where the blocks are already stored |
| `report_lint.py` | Unit-aware adjudication for ratio metrics |

A report stating `debt_to_equity` as `61.5%` against a snapshot holding `0.0601`
now produces a `[contradiction]` naming the correct value, rather than passing
silently.

Two things this plan predicted wrongly, recorded because the same guesses would
otherwise be repeated for 1b:

**`report_lint` needed more than tolerances, and no tolerances at all.** The 1%
`_DEFAULT_TOLERANCE` was already right for ratios, so `_METRIC_TOLERANCE` gained
no entries. What it did need was the rule below, which the plan did not
anticipate — "adding a metric requires no linter change" held for the market
metrics and not for these.

**A ratio has two honest forms.** `debt_to_equity` is in `_RATIO_METRICS`, where
percent- and multiple-marked readings are both kept, and the snapshot prints both
on purpose. Adjudicating both against one unscaled figure would have flagged one
of the two *correct* forms on every report quoting the snapshot faithfully — a
guaranteed false positive, discovered only when the code was written. The stored
figure is dimensionless and the statement's own marker decides what it is
compared to. See `architecture.md`, "A ratio has two honest forms".

Also unchanged from the plan, and worth keeping in view for 1b: block and figures
resolve and cache together, since they were already computed in one pass; and an
unavailable snapshot contributes no figures rather than zeroed ones, because zero
is a real leverage reading.

### 1b — Series metrics *(landed)*

`ocf` and `fcf` carry one value per period, which is why `_SERIES_ALIASES` keeps
them out of the conflict check: five quarters of operating cash flow are five
facts, not a self-contradiction. Adjudicating them needs an interface wider than
`Mapping[str, float]` — a metric maps to the period series, not to one number.

The return justifies the widening. The cross-label check currently says that one
figure appears under two incompatible labels and that one of them was read from
the wrong column. With the real per-period values in hand it can say **which**:
*−2.54B is the Q1 free cash flow, not operating cash flow.* That is the exact
defect three agents propagated, and naming the wrong column is the difference
between a warning a reader must investigate and one they can act on.

It does, on the report that shipped it. Linted against INTC's own snapshot, the
2026-08-06 18:29 run now reads *OCF is stated as -2.54B, but that is the verified
simplified FCF for the quarter ending 2026-03-31*, with the quarter's real OCF of
1,096M beside it, and the vaguer cross-label warning it used to get is gone. The
four other saved INTC runs gained no finding.

What the plan got wrong, for whoever extends this to margins:

**It is identification, not adjudication.** The plan said a metric maps to its
series, which suggested each reading would be checked against it. It cannot be:
a prose figure rarely says which period it is, and the linter has no period
concept to bind one with. What the series supports is a membership test — does
this amount appear among the verified values of its own label, or of the other
one? Only the second, with no match under its own label, produces a finding. A
cash-flow figure that matches nothing verified is **not** flagged, because TTM
sums, older years and the company-defined FCF are all legitimate and absent from
the snapshot. So the "wrong but stated consistently" case that 1a catches for
scalars stays uncaught for series. That is the honest limit, not a gap to close
with a looser rule.

**The cross-label check had never needed units.** It compared raw numbers, so
`-2.54` matched `-2.54` whatever followed them. Real amounts need the magnitude
the writer used — `$7.01B`, `$9,697M`, `70.06亿美元` — and the linter now reads it.
A figure with no magnitude (an unmarked table cell in millions) is not
adjudicated at all.

**Sign is load-bearing.** INTC's 2025 Q3 operating cash flow is +2,546M and its
2026 Q1 free cash flow is −2,540M, 0.24% apart in absolute value. Comparing
magnitudes would have reported a faithful OCF figure as a mislabelled FCF one on
real data. Amounts are compared signed.

**Prose reaches cash flow through verbs.** "Operating cash flow surged to $7.01
billion" is refused by the general binder, correctly. A narrow series-only binder
accepts a few movement verbs, and a reading bound that way feeds adjudication
alone, never the self-consistency check whose false-positive budget was set on
the strict binder.

### What stage 1 deliberately leaves out

**Period-bearing ratios stay on the spread check.** A margin means nothing
without its period, and the linter's metric vocabulary has no period concept.
Adjudicating a period-bearing figure against a single scalar would fire whenever
a report legitimately discusses an earlier quarter — manufacturing exactly the
false-positive class that two rounds of lint fixes were spent eliminating. A
warning block that cries wolf is one readers learn to skip, and that failure is
more expensive than the coverage it would buy.

`debt_to_equity` and `current_ratio` are point-in-time balance-sheet values with
no period ambiguity, which is why the first cut is drawn there. Extending to
margins means giving metric keys a period, and that is its own piece of work with
its own false-positive budget — not a widening of this one.

## Stage 2 — A primary source under the vendor

Every fundamentals cross-check today compares a vendor against itself.
`_append_operating_income_crosscheck` states its own ceiling plainly:

> This detects internal inconsistency only. When the vendor's own expense row is
> itself understated, no arithmetic over its numbers can recover the filed
> figure.

The comparison is also one-sided on purpose: a recomputed figure *below* the
reported one means the vendor booked less expense than it itemised, which is its
defect; *above* only means this code does not know every expense row in use, and
flagging that would blame a vendor for a gap in our own enumeration. Both
choices are right, and both are bounded by the same thing — the check has
nothing to look at except the vendor. A period it marks `consistent` is not
thereby confirmed.

SEC EDGAR's `companyfacts` API gives it something: XBRL-tagged values, no API
key, and an accession number per fact that connects directly to the existing
provenance stamp.

Three existing contracts constrain how it lands:

1. **Look-ahead filtering keys on the filing date, not the period end.** A
   quarter ending 30 June is filed weeks later; filtering on the period end
   feeds a July backtest figures that were not public until August. This is the
   shape of #1115 with a different vendor attached, and it is the one mistake
   here that silently corrupts historical results rather than failing loudly.
2. **EDGAR joins the `data_vendors` chain; it is not added silently.** The
   configured vendor list is the exact resolution chain — a request must never
   be routed to a vendor the user did not choose.
3. **US registrants only.** `0700.HK` and its neighbours still resolve through
   the existing vendors, so the one-sided cross-check stays as the fallback and
   is upgraded to two-sided only where a filing is actually available.

### The fetch layer *(landed)*

`dataflows/sec_edgar.py` serves the three statement tools when `sec_edgar` is in
the `fundamental_data` chain. It is off by default. `resolve_filed_statement`
returns the same data as records rather than CSV, for the check below to consume.

Compared with Yahoo across INTC, AMD, AAPL, NVDA and JPM, 306 of 316 overlapping
figures agree, subtracted quarters included. **All ten that do not are operating
income**, and the gap is not rounding:

| INTC period | As filed | Vendor |
|---|---:|---:|
| 2026 Q2 | 1,796M | 1,966M |
| 2026 Q1 | **−3,136M** | **+934M** |
| FY2025 | −2,214M | −23M |
| FY2024 | −11,678M | −4,708M |

What the plan got wrong, or did not see:

**The company-defined free cash flow is not reachable this way.** This section
used to say the gap `87634ce` documented — Intel's +4,450M simplified against
−8,419M as the company reports it — could be resolved with filings in reach. It
cannot. A non-GAAP measure is not XBRL-tagged: no Intel fact carries that value,
and no free-cash-flow concept exists among them. It lives in press-release prose,
and reading it out of there is the kind of guess the gates exist to avoid. The
gap stays disclosed.

**Most standalone quarters are not filed.** 10-Q cash flows are year-to-date and
a 10-K gives only the year, so Q2, Q3 and every Q4 are subtractions, printed with
the spans subtracted. The shorter span must be the value known when the longer
was filed: Intel restated Q1 2021 cash flow three months before it restated H1,
and mixing the two vintages gives a Q2 nobody reported. EPS is never subtracted,
because the share count moves, so Q4 EPS stays blank.

**Filed is not the same as right.** Intel's 2024 Q2 10-Q tags its H1 2023
comparatives with H1 2022 dates, so the API holds two H1 2022 operating incomes
and nothing in the data says which is the slip. The filing-date cutoff keeps the
later one out of runs dated before it; it does not make it correct.

**The other vendors infer the filing date.** Yahoo and Alpha Vantage carry no
filing date, and Yahoo's separate filing list has gaps (Intel's July 2026 10-Q is
missing from it), so for historical runs they wait a fixed lag after the period
end instead. Contract 1 therefore holds exactly for EDGAR and conservatively for
the others. The rules are in `dataflows/point_in_time.py` and their cost is in
[`backtesting.md`](backtesting.md). Using filing dates in the snapshot too would
remove the lag for US issuers.

**Until the check below exists, enabling EDGAR creates a visible disagreement.**
The verified snapshot is still built from Yahoo, and agents are told the snapshot
stands when sources conflict. For operating income that rule currently favours the
weaker source. This is the main reason the default has not changed.

### Adjudicating the vendor

Still to build: the operating-income cross-check compares against the filed value
wherever one exists, and the snapshot states the filed figure. Match periods with
a tolerance — Yahoo labels Intel's quarter 2026-06-30 and the filing says
2026-06-27.

## Stage 3 — Keep the source text a relayed figure came from

`architecture.md` lists scope discipline as a rule that cannot be enforced
deterministically, "no source text to diff against". That is true of the code as
written, but it describes a data-layer choice rather than a fixed limit: the
article text is in hand when it is fetched, and it is simply not kept.

What keeping it buys is worth stating precisely, because it is less than it
first appears.

**Deterministically checkable:** whether a figure attributed to news appears in
any retrieved source at all. That catches a number with no provenance.

**Not deterministically checkable:** scope widening itself. Distinguishing
"*server-product* ASP up 48%, driven by product mix" from "Intel CPU prices up
48%" is a semantic comparison. The three gates deliberately ask an LLM nothing,
and the alternative within that constraint is keyword-overlap heuristics — the
category this codebase is right to be wary of, since a warning block's precision
matters more than its reach.

So stage 3's deliverable is **traceability, not enforcement**: every relayed
figure carries a link back to the source sentence, so the check a person
performs takes one click instead of a search. That follows the rule the rest of
the codebase already applies to gaps it cannot close — disclose it, rather than
resolve it quietly in whichever direction suits.

Whether a heuristic check belongs on top is a question to answer after the
sources are retained and can be tried against real cases, not before.

## Sequencing

| # | Work | Depends on | Size | State |
|---|---|---|---|---|
| 1 | `FundamentalFacts`; scalar metrics reach adjudication | — | Medium | **Landed** |
| 2 | Series interface; cross-label names the wrong column | 1 | Medium | **Landed** |
| 3 | `dataflows/sec_edgar.py`; look-ahead by filing date; vendor chain | — | Large | **Landed** |
| 4 | Two-sided operating-income check; filed figures in the snapshot | 2, 3 | Medium | Next |
| 5 | News source retention and figure traceability | — | Medium | |

1 and 3 are independent — the EDGAR fetch layer does not need the structured
snapshot — but 4 needs both. 5 touches none of the others and can land at any
point.

The ordering is not arbitrary. Stage 1 is the prerequisite for stage 2 being
worth much: reaching a primary source is of limited use while the figures derived
from it are still discarded at the moment they are formatted. And stage 1 pays
for itself alone, by putting the four metrics with the worst track record under
the same adjudication the market figures already get.
