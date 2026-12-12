# Changelog

All notable changes to TradingAgents are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
Breaking changes within the 0.x line are called out explicitly.

## [Unreleased]

Verification work: three deterministic gates around the LLM pipeline, a harness
for measuring whether the pipeline's components change its decisions, browser and
index outputs for finished runs, and a CLI that runs without a terminal.

Every numeric defect fixed below was found in a shipped report, and each one
survived a Bull/Bear debate that ran exactly as designed. Bull and Bear read the
same four report fields and, until this cycle, neither had a route back to the
source — so a wrong figure arrived not as a claim either could dispute but as a
shared premise. That is why verification is a separate layer rather than a
sharper prompt. [`docs/architecture.md`](docs/architecture.md) records the
reasoning in full.

### Added

- **Backtest harness.** `python -m tradingagents.backtest` scores each rating
  against the realized forward return and compares it — paired, on an identical
  grid — against `always_buy`, `random_uniform`, and `random_matched` (the
  pipeline's own rating distribution, randomly reassigned). Confidence intervals
  bootstrap clustered on the decision date, since same-day decisions across
  tickers share a market factor. `--knowledge-cutoff` reports pre-cutoff dates
  separately rather than dropping them, `--dry-run` prices a run before it
  spends, and `--cache` makes an interrupted one resumable. A positive-control
  test establishes that a null result means no edge rather than a harness that
  cannot find one. See [`docs/backtesting.md`](docs/backtesting.md).
- **Ablation runner.** Only four of the graph's twelve decision nodes fetch new
  information; `python -m tradingagents.backtest.ablation_cli` measures whether
  the other eight change the outcome. Suites: `analysts_drop_one`,
  `analysts_solo`, `debate_depth`, `risk_depth`. Arm names derive from the
  configuration, so one cache file serves every arm and two differently
  configured arms cannot silently serve each other's decisions. Each comparison
  states its resolvable effect size, so an underpowered null stays
  distinguishable from evidence that a component does nothing.
- **HTML reports.** `python -m tradingagents.webreport` renders a finished run as
  one self-contained file — inline CSS and SVG, no external requests — and a
  saved run now writes `complete_report.html` beside the markdown automatically.
  `--html` adds charts to both backtest CLIs. Markdown stays the source of truth:
  the HTML is generated from it, report bodies render as untrusted content, and a
  renderer failure costs the run nothing. Opt out with `--no-html` or
  `TRADINGAGENTS_REPORT_HTML=false`. See
  [`docs/html-reports.md`](docs/html-reports.md).
- **Gate 3 — report lint.** A deterministic pass over the assembled markdown
  recomputes stated divisions, flags a metric written as both a percent and a
  multiple with the same value, and reports one metric carrying two incompatible
  values. Where the run resolved a verified market block, figures are adjudicated
  against it rather than only against each other — which names *which* value is
  wrong, and catches a figure that is wrong but stated consistently, the shape a
  spread check cannot see at all. Extraction is deliberately conservative: a
  reading is dropped rather than guessed. Linting never raises, and the report is
  written whether or not it succeeds.
- **Balance-sheet ratios reach that adjudication too.** `debt_to_equity` and
  `current_ratio` are retained as a record rather than formatted away, so a
  report stating one of them wrongly is told which value is right. A ratio has
  two honest forms — the snapshot prints `6.01%  (= 0.0601x)` — so the stored
  figure is dimensionless and the statement's own marker decides what it is
  compared to; feeding one unscaled number to both would flag one of the two
  *correct* forms on every faithful report. A **bare** number gets neither, and
  keeps the spread check: whether `6.01` against a verified `0.0601` is a unit
  error or a missing percent sign is not recoverable from the text, and a
  contradiction names one value as wrong. Period-bearing ratios stay out for the
  neighbouring reason — a margin has a period to disagree about first.
- **A mislabelled cash-flow figure is named.** The snapshot retains the OCF and
  FCF amounts it prints, per period, and the cross-label check uses them: a
  figure stated as OCF that is no verified OCF but is a verified FCF is reported
  as a contradiction naming the period and both real values — *OCF is stated as
  -2.54B, but that is the verified simplified FCF for the quarter ending
  2026-03-31*, on the INTC report that shipped exactly that error. Only a positive
  identification speaks: an amount matching nothing verified (TTM, older years,
  the company-defined FCF) stays unflagged. The linter now reads the magnitude a
  figure was written in (`$7.01B`, `$9,697M`, `70.06亿美元`) and compares amounts
  signed.
- **SEC EDGAR as a statements vendor.** Opt in with
  `data_vendors["fundamental_data"] = "sec_edgar,yfinance"` and
  `SEC_EDGAR_USER_AGENT`. US registrants only. Figures are filtered by the date
  they were *filed* and taken at the value known then, quarters that exist only
  as year-to-date differences are labelled as subtractions, and every column
  names its accession numbers. The default is unchanged: the verified snapshot
  is still built from Yahoo, whose operating income differs from the filed
  figure in ten of the periods compared. See
  [`docs/data-provenance-roadmap.md`](docs/data-provenance-roadmap.md).
- **Code-revision provenance.** Each report header carries the revision that
  produced it (`Generated: … · code fd0dc45`, or `fd0dc45+local-changes`). The
  revision resolves from the package's own location rather than the working
  directory, and an untracked location reports `unknown` plus the path it was
  imported from — because a stale `pip install .` copy running beside a current
  checkout is exactly the case that made this necessary.
- **Run index.** `tradingagents/run_index.py` reads what each report directory
  already records and renders one row per run — rating, price target, code
  revision, and a status of `ok`, `incomplete`, `N warnings`, `N unvalidated`,
  `unknown code`, or `local changes`. It is refreshed as part of every save, so
  a run whose numbers failed to reconcile is visible without opening it. Rebuild
  over any directory with `python -m tradingagents.run_index reports`
  (`--markdown` for the text form). Scanning never re-runs the linter and never
  raises. Opt out with `--no-index` or `TRADINGAGENTS_REPORT_INDEX=false`.
- **Non-interactive runs.** `tradingagents analyze --non-interactive` (`-y`) runs
  an analysis end to end without a single prompt, alongside `--ticker`, `--date`,
  `--analysts`, `--save-to`, `--no-save`, and `--display/--no-display`. The flag
  is the whole contract: it never prompts, and a missing value names itself and
  exits 2 rather than reaching for a terminal that is not there. The resolved
  report directory is echoed as the last line of stdout. Supplying the input
  flags *without* `--non-interactive` simply pre-fills those steps.
- **Verified snapshots in the debate.** Both snapshots are resolved once at run
  start, stored on the state, and injected into the Bull, the Bear, the Research
  Manager, the Trader, and the Portfolio Manager. The rule travelling with them
  is the point: where a report, a debate turn, or a social post disagrees with a
  verified figure, the verified figure stands and the conflict is named — not
  averaged, not quietly resolved toward whichever reading suits.
- **Evidence tiers and scope discipline.** `agents/utils/evidence_policy.py`
  distinguishes a number computed from a filing from one typed on a message
  board: the sentiment analyst marks the quantitative claims it relays, and every
  downstream agent carries a rule that an unverified number stays unverified no
  matter how often the debate history repeats it. A companion rule keeps a
  figure's scope — which part of the business it covers, what drove it, and its
  comparison basis — since widening scope is a stronger claim than the source
  made, not a summary of it.
- **Bar settlement status.** `dataflows/session_status.py` classifies the newest
  daily bar as `FINAL`, `IN-PROGRESS`, or `UNKNOWN` from the instrument's own
  exchange calendar. Yahoo publishes a partial candle while a session is open —
  its close is the last trade, not the settlement price — and nothing downstream
  could otherwise tell that row apart from a settled one.
- **Stop-loss geometry checks.** `PositionIntent` makes a Sell say whether it
  opens a short or trims a long, and a model validator rejects a stop on the
  wrong side of entry for the stated intent. The ATR distance is computed in
  Python and printed beneath the proposal. A priced proposal with no stop now
  says so and names where a 1× ATR stop would have sat, rather than rendering
  nothing and looking like one that passed inspection.
- **MiMo and oMLX providers** — Xiaomi MiMo and local oMLX OpenAI-compatible
  endpoints, with model selections, configuration examples, and validation.
- **`docs/architecture.md`** — the node walk, the three gates, evidence tiers,
  and a table of which rules can be enforced deterministically and which are only
  asked for in a prompt.

### Changed

- **A save failure now exits 1.** It previously printed the error and returned 0,
  which for a scripted caller is the worst available answer: success reported for
  a run whose only deliverable was never written. **Breaking** for scripts that
  read the exit code of `analyze`.
- **Vendor price statistics are gone from the output.** `fiftyDayAverage` and its
  neighbours are computed on a different schedule and basis than the technical
  snapshot's, which put a 50-day average of 512.95 in one section of a report
  whose other section said 514.33. Both snapshots now read the same settled OHLCV
  frame. **Breaking** for code reading those fields out of the fundamentals
  payload.
- **A rejected structured proposal earns one retry** with the validator's
  complaint fed back, and rejections are distinguished from capability failures —
  retrying a provider that cannot emit structured output at all is pointless.
  Anything still reaching the free-text path is prefixed with a notice naming the
  checks that did not run. A silently bypassed guard is worse than no guard.
- **The verified fundamentals snapshot is injected, not offered as a tool.** A
  prompt cannot make a model call a tool, and on a shipped run the analyst simply
  did not — sourcing every ratio from the raw vendor dump instead. It now arrives
  in the system message, cached per (ticker, date), with an explicit unavailable
  notice on failure.
- **Fundamentals figures carry their definition and period.** Every free-cash-flow
  column reads `simplified FCF (OCF − capex)`, with a note that a company-defined
  measure exists and can carry the opposite sign; vendor ratios are relabelled
  `(vendor ratio)` and carry no period the reader may assume; margins and their
  period-on-period change print with their operands (`+0.98 pp (40.36% −
  39.38%)`).
- **On-disk consumers no longer import the LLM stack.** `tradingagents.agents`
  exports lazily (PEP 562), `UNVALIDATED_MARKER` moved to the stdlib-only
  `evidence_policy`, and the langgraph warning filter moved to `graph/_compat`.
  A module that only reads finished reports off disk previously pulled in 230
  langchain and langgraph modules, and became unusable whenever that stack was.
  The public API is unchanged.
- **`resolve_verified_evidence` returns a `VerifiedEvidence` record** rather than
  a `(market, fundamentals)` tuple, so the figures it now also carries — and the
  per-period series still to come — are added as fields instead of breaking every
  unpacking call site again. **Breaking** for callers unpacking the old pair;
  `TradingAgentsGraph.resolve_verified_evidence` is the public one.

### Fixed

- **Historical runs no longer see data that was not public yet.** Yahoo and Alpha
  Vantage statements were cut off by fiscal period end, so a quarter was visible
  weeks before it was filed; the company overview and the snapshot's vendor-ratio
  check returned today's values for any date; StockTwits, Reddit and Polymarket
  returned today's posts and odds; and FRED returned months not yet released, at
  revised values. Dates more than five days old now wait out a publication lag,
  withhold current-only fields and feeds, and request the FRED vintage of that
  date. The data a live run receives is unchanged. `curr_date` is now required by the three statement
  tools and the prediction-market tool. **Backtest results produced before this
  change used leaked inputs**: cached decisions from them are ignored, so those
  points run again. See [`docs/backtesting.md`](docs/backtesting.md).
- **Yahoo news window is UTC and end-exclusive.** The upper bound was inclusive,
  so an article stamped exactly midnight after `end_date` leaked into a
  historical run; flat epoch timestamps were parsed in host-local time, making
  filtering machine-dependent. (#1126)
- **OHLCV cache reuse follows session settlement, not the host's calendar.**
  "Is the requested date before today" and "has the session settled" have the same
  answer only in the Americas: at 06:26 in Taipei, a request for the previous
  session looked like history although New York had closed two hours earlier, so
  a file holding Yahoo's partial candle was judged immutable and reused. Reuse
  now depends on whether the file was written after the requested session
  settled. Also fixes the case the old rule missed entirely — a cache written
  days *before* the requested date cannot hold that session's rows at all, yet
  compared as history and was served. A same-day cache is additionally governed
  by a TTL. (#1150)
- **Unit conventions in the vendor payload.** yfinance's `info` dict mixes
  fractions, percents, and bare multiples in one flat namespace; dumping them
  unlabelled produced "debt/equity 6.01, relatively high" for a company whose
  debt is 6% of equity. Every value now renders with its unit inline, and both
  readings where a value can honestly be read two ways.
- **Vendor operating income is checked against its own line items.** yfinance
  reported one quarter's operating income as 1,966M while the expense rows it
  itemised just above gave 1,805M — a restructuring charge listed and then not
  deducted. The snapshot rebuilds the figure from gross profit minus itemised
  operating expenses and prints both. The comparison is deliberately one-sided:
  blaming a vendor for our own incomplete enumeration of expense rows is how a
  warning block loses its reader.
- **Each vendor ratio's period is resolved rather than assumed.** `profitMargins`
  is trailing-twelve-month and `operatingMargins` is the most recent quarter
  alone; the field table asserted TTM on both, which let a single quarter's
  12.19% operating margin be reported as the trailing figure against 7.55% from
  four quarters of the vendor's own statements.
- **Rows whose label promises a gain while holding a negative value** are flagged.
  A "Gain On Sale Of Security" of −12,476M was published as a 12.43B non-cash
  gain and used to explain away the quarter's net loss, when it was the largest
  single cause of it.
- **One number under two incompatible labels** is caught. Operating and free cash
  flow differ by capital expenditure, so the same figure cannot be both — yet
  three agents in turn quoted an FCF figure as operating cash flow, the last
  calling it verified. Table columns are now read by position against their
  header, and a detached minus in `-$2.54B` is applied.
- **Report-lint false positives**, in two rounds, taking the four reports on hand
  from five false warnings to zero while keeping every genuine conflict: a
  trailing-comma guard that truncated `$111.52` to `111`; a number taken as a
  metric's value merely for appearing near its label; a percent-marked value read
  as a second price reading; the linter re-reading its own evidence line on a
  saved report; `vs` pairs, where which side is the metric is not recoverable
  positionally; bracketed indicator lookbacks like `ATR (14)` read as values; and
  `≈` missing from the hedge detector, so a rounded restatement counted as a
  second measurement.
- **The transaction marker survives a structured fallback.** `render_trader_proposal`
  does not run on the fallback path, so a shipped report carried no
  `FINAL TRANSACTION PROPOSAL` line at all. It is restored from the prose only
  when one action is labelled unambiguously; conflicting or absent labels yield
  an explicit `UNDETERMINED`, because a guessed direction under that marker reads
  exactly like a validated one.
- **Rating parsers skip blockquoted lines.** The unvalidated notice is prepended
  to the section it describes, so a schema rejection quoting the allowed values
  ("Input should be 'Buy', 'Overweight', …") sat above the decision — and a lint
  warning block quotes rating words verbatim. A notice is commentary about the
  output, not the output.
- **Schema-only structured agents no longer prime tool calls.**
  `with_structured_output` binds a single tool, so a primed model emitted an
  unknown `web_search` call and the attempt was discarded for a free-text retry,
  costing a round trip and the typed output. (#1130)
- **An unusable Windows terminal reports itself** instead of surfacing a raw
  `NoConsoleScreenBufferError` traceback before the first prompt. (#1138)
- **The run index subtitle agrees with its count** — a one-run directory was
  titled "1 runs".

## [0.3.1] — 2026-07-05

Correctness and stability patch: data look-ahead, graph-router crash-safety,
checkpoint identity, crypto sentiment sources, and configurable resilience.

### Fixed

- **Alpha Vantage look-ahead filter now runs.** The fundamentals payload is a
  JSON string, so the dict-only guard skipped filtering and future-dated reports
  leaked into historical runs; parse before filtering. (#1115, @zachthebird)
- **News analyst prompt matches the tool.** The prompt advertised
  `get_news(query, ...)` but the tool takes a ticker; aligned to stop
  hallucinated free-text query calls. (#1116, @shcheuk)
- **Shared debate/risk routers can't crash mid-run.** Both routers return more
  targets than any one edge mapped; every edge now shares the complete path map,
  so a fall-through under prompt/i18n/refactor drift stays routable.
  (#1088, @Fr3ya, @sa7an7, @Sushanth012)
- **Checkpoint resume respects graph shape.** The thread id folds in selected
  analysts, debate/risk depth, and asset mode, so a resume under different
  choices no longer continues the wrong graph. (#1089, @bossjoker1, @Ghraven)
- **Crypto sentiment sources resolve.** StockTwits lists crypto as `<BASE>.X`
  (Yahoo's `BTC-USD` 404s) and Reddit needs the base symbol to match; the social
  path now maps crypto correctly for both. (#1113, @suremadoreai)

### Added

- **Configurable LLM retry budget.** `llm_max_retries` /
  `TRADINGAGENTS_LLM_MAX_RETRIES` is forwarded to every provider, so a transient
  429 burst no longer aborts a run. (#1091, @yanggaome)
- **Bedrock API-key auth.** `AWS_BEARER_TOKEN_BEDROCK` authenticates Amazon
  Bedrock without AWS access keys and takes precedence over an ambient
  `AWS_PROFILE`. (#1103, @praxstack)
- **Latest Claude models.** Added Claude Sonnet 5 (`claude-sonnet-5`) and
  Fable 5 (`claude-fable-5`); effort control now covers the Claude 5 line.

## [0.3.0] — 2026-06-22

Stabilization and extensibility release: a CI gate, a unified verified
data-access contract, a provider and data-vendor registry, and a maintenance
sweep that hardened config precedence, the model catalog, data resilience, and
structured output.

### Added

- **CI gate.** GitHub Actions runs the pytest suite across Python 3.10-3.13,
  strict `ruff`, and a clean-install smoke that imports the package and CLI to
  catch undeclared dependencies. (#994, #197)
- **Provider registry.** OpenAI-compatible providers register as a single spec,
  and a generic `openai_compatible` endpoint covers vLLM, LM Studio, and relays.
  Adds NVIDIA NIM, Kimi, Groq, Mistral, and a native Amazon Bedrock client.
- **Macro and prediction-market vendors.** FRED macro indicators and Polymarket
  event probabilities, surfaced to the news and macro analysts.
- **Programmatic report output.** `TradingAgentsGraph.save_reports()` writes the
  same report tree the CLI produces, for headless and API runs. (#1037)
- **Env-configurable reasoning depth** via `TRADINGAGENTS_OPENAI_REASONING_EFFORT`,
  `TRADINGAGENTS_GOOGLE_THINKING_LEVEL`, and `TRADINGAGENTS_ANTHROPIC_EFFORT`,
  each gated to the models that accept it.

### Changed

- **Verified data-access contract.** Symbol normalization on every vendor path
  (identity, returns, CLI, news); the configured vendor list is the exact
  resolution chain with no silent fallback to unselected vendors; a typed
  `VendorError` taxonomy; look-ahead-safe news windows; stale-OHLCV rejection;
  inclusive yfinance date ranges.
- **Config precedence.** An explicit `TRADINGAGENTS_*` value or CLI flag now wins
  over interactive defaults for debate and risk round counts,
  `--checkpoint / --no-checkpoint`, and the Docker provider profile; invalid
  boolean env values fail loudly. (#975, #976, #977)
- **Current-generation model catalog.** Refreshed provider lineups; retired
  `gpt-4.1`, Claude Sonnet 4.5, and the Gemini 2.5 line.
- **Optional vendors degrade** instead of aborting a run: a failed macro or
  prediction-market lookup returns a no-data sentinel.
- **Analyst prompts lead with the current date** so tool-call date ranges anchor
  to the run date rather than the model's training cutoff. (#836)

### Fixed

- **Instrument identity.** Deterministic ticker-to-company resolution prevents
  wrong-company hallucination, and a verified market-data snapshot grounds price
  and indicator claims. (#814, #830)
- **Social and market data sources.** Reddit RSS-first with 429 backoff,
  StockTwits transport hardening, and Alpha Vantage timeout plus
  key-versus-rate-limit handling.
- **Structured output.** Local OpenAI-compatible servers no longer reject
  object-form `tool_choice`; a thinking model that returns no parsed result falls
  back to free text; null-ish strings in optional price fields coerce to `None`.
  (#1038, #1051, #1057)

### Removed

- The no-op `analyst_concurrency_limit` config knob; parallel analyst execution
  is planned for a later release. (#979)
- The unused committed `uv.lock`. (#1030)

### Contributors

Thanks to everyone who shaped this release through code, design, and reports:

[@CadeYu](https://github.com/CadeYu), [@Zavianx](https://github.com/Zavianx), [@weijianz-opc](https://github.com/weijianz-opc), [@naltun](https://github.com/naltun), [@brahmasky](https://github.com/brahmasky), [@nik2208](https://github.com/nik2208), [@thieucong98](https://github.com/thieucong98), [@Derekko-web](https://github.com/Derekko-web), [@LukiPrince](https://github.com/LukiPrince), [@Eddieargenal](https://github.com/Eddieargenal), [@Ghraven](https://github.com/Ghraven), [@ms32035](https://github.com/ms32035), [@yting27](https://github.com/yting27), [@nyxst4ck](https://github.com/nyxst4ck), [@KenCheung-AIxFinance](https://github.com/KenCheung-AIxFinance), [@yangyusheng2n](https://github.com/yangyusheng2n), [@fareloj](https://github.com/fareloj), [@haosenwang1018](https://github.com/haosenwang1018), [@octo-patch](https://github.com/octo-patch), [@seifenk](https://github.com/seifenk), [@CaoYuhaoCarl](https://github.com/CaoYuhaoCarl), [@mihailnica10](https://github.com/mihailnica10), [@Dado-hash](https://github.com/Dado-hash), [@Handsomemikezzz](https://github.com/Handsomemikezzz), [@ydhawesome](https://github.com/ydhawesome), [@macd2](https://github.com/macd2), [@AyushKar2005](https://github.com/AyushKar2005), [@wildhuman](https://github.com/wildhuman), [@robert23kim](https://github.com/robert23kim), [@bngness](https://github.com/bngness), [@tedix-rodrigo](https://github.com/tedix-rodrigo), [@malaccan](https://github.com/malaccan), [@rfalken78](https://github.com/rfalken78), [@dengli1971-droid](https://github.com/dengli1971-droid), [@proofconcept39](https://github.com/proofconcept39), [@prasta1](https://github.com/prasta1), [@liximin](https://github.com/liximin), [@jeffhuen](https://github.com/jeffhuen), [@mazar](https://github.com/mazar), [@soyangelromero](https://github.com/soyangelromero), [@CNQQC](https://github.com/CNQQC), [@dovetaill](https://github.com/dovetaill), [@fperdigon](https://github.com/fperdigon), [@gyx09212214-prog](https://github.com/gyx09212214-prog), [@RSXLX](https://github.com/RSXLX).

## [0.2.5] — 2026-05-11

### Added

- **Grounded Sentiment Analyst.** The renamed `sentiment_analyst` now reads
  real Yahoo News, StockTwits, and Reddit data before generating its report,
  replacing the prior flow that could fabricate social posts under prompt
  pressure. (#557, #607)
- **MiniMax provider** with the full M2.x catalog (M2.7 / M2.5 / M2.1 / M2
  plus highspeed variants, 204K context). Dual-region: Global
  (`MINIMAX_API_KEY`) and China (`MINIMAX_CN_API_KEY`).
- **Dual-region Qwen and GLM** with separate keys per region — international
  (`DASHSCOPE_API_KEY`, `ZHIPU_API_KEY`) and China (`DASHSCOPE_CN_API_KEY`,
  `ZHIPU_CN_API_KEY`), selectable via a secondary region prompt. (#758)
- **`TRADINGAGENTS_*` env-var configurability for `DEFAULT_CONFIG`.** Override
  `llm_provider`, deep/quick model IDs, `backend_url`, `output_language`,
  debate-round counts, checkpoint flag, and benchmark ticker via `.env` with
  type-aware coercion (string / int / bool). (#602)
- **Interactive API-key detection in the CLI.** When the selected provider's
  key is missing, the CLI prompts for it and persists the value to `.env`
  so the analysis run continues without restart.
- **Remote Ollama support.** `OLLAMA_BASE_URL` points the CLI and the
  programmatic client at a remote `ollama-serve`. The CLI surfaces the
  resolved endpoint and warns on common malformed inputs. Adds a
  `"Custom model ID"` option for models pulled via `ollama pull`. (#648, #768)
- **Configurable news-fetch parameters** in `DEFAULT_CONFIG` — per-ticker
  article limit, macro headline limit, lookback window, and macro search
  queries. (#606, #683)
- **Configurable alpha benchmark** for non-US tickers. Replaces hardcoded
  SPY with regional indices for `.NS` (^NSEI), `.T` (^N225), `.HK` (^HSI),
  `.L` (^FTSE), `.TO` (^GSPTSE), `.AX` (^AXJO), `.BO` (^BSESN); explicit
  `benchmark_ticker` override available. Eliminates FX drift dominating
  alpha for non-USD listings. (#628, #684)
- **Multi-language output covers every user-facing agent** — researchers,
  risk debators, research manager, and trader, ending the previous
  partial-localization reports. (#575)
- **Model catalog refresh.** OpenAI GPT-5.5 frontier, Anthropic Claude Opus
  4.7, Gemini 3.1 Flash-Lite GA, xAI Grok 4.20, Qwen 3.6 line. Versioned IDs
  only; auto-shifting aliases moved to the `"Custom model ID"` option.

### Changed

- **Sentiment Analyst** is now consistently named across the CLI dropdown,
  status panel, and final reports (previously the backend was renamed but
  the CLI still said "Social Analyst"). The `AnalystType.SOCIAL = "social"`
  wire value is kept for saved-config back-compat.

### Fixed

- **Structured output works on DeepSeek V4 / reasoner and MiniMax M2.x.**
  Those providers reject `tool_choice` per their tool-calling docs; the
  binding flow now skips it automatically via a capability table.
- **`pip install .` installations pick up the project `.env`** when running
  the CLI as a console script. (#747)
- **Reports save end-to-end** — streamed chunks were previously dropped from
  `complete_report.md`. (#719, #736)
- **Ticker prompt preserves exchange suffixes** (`.SH`, `.SZ`, `.SS`, `.HK`,
  `.T`, etc.) for A-share, HK, Tokyo, and other non-US flows. (#770)
- **Docker permission errors** no longer block first-run write to
  `~/.tradingagents/`. (#519, #627, #672, #771)
- **Config state no longer leaks between runs** when sub-dicts are mutated;
  `set_config` partial updates preserve sibling defaults. (#788)
- **`max_recur_limit` config actually applies** — previously read but not
  forwarded to the propagator. (#764)
- **Missing-API-key error** names the exact env var to set. (#680)
- **Quieter startup** — suppressed the noisy upstream
  `LangChainPendingDeprecationWarning` from langgraph-checkpoint; will be
  removed once that package ships its fix.

### Security

- **Ticker path-traversal validation** at every filesystem-path site (cache,
  checkpoint database, results) so a malicious ticker cannot escape its
  intended directory. (#618)

## [0.2.4] — 2026-04-25

### Added

- **Structured-output decision agents.** Research Manager, Trader, and Portfolio
  Manager now use `llm.with_structured_output(Schema)` on their primary call
  and return typed Pydantic instances. Each provider's native structured-output
  mode is used (`json_schema` for OpenAI / xAI, `response_schema` for Gemini,
  tool-use for Anthropic, function-calling for OpenAI-compatible providers).
  Render helpers preserve the existing markdown shape so memory log, CLI
  display, and saved reports keep working unchanged. (#434)
- **LangGraph checkpoint resume** — opt-in via `--checkpoint`. State is saved
  after each node so crashed or interrupted runs resume from the last
  successful step. Per-ticker SQLite databases under
  `~/.tradingagents/cache/checkpoints/`. `--clear-checkpoints` resets them. (#594)
- **Persistent decision log** replacing the per-agent BM25 memory. Decisions
  are stored automatically at the end of `propagate()`; the next same-ticker
  run resolves prior pending entries with realised return, alpha vs SPY, and
  a one-paragraph reflection. Override path with `TRADINGAGENTS_MEMORY_LOG_PATH`.
  Optional `memory_log_max_entries` config caps resolved entries; pending
  entries are never pruned. (#578, #563, #564, #579)
- **DeepSeek, Qwen (Alibaba DashScope), GLM (Zhipu), and Azure OpenAI**
  providers, plus dynamic OpenRouter model selection.
- **Docker support** — multi-stage build with separate dev and runtime images.
- **`scripts/smoke_structured_output.py`** — diagnostic that exercises the
  three structured-output agents against any provider so contributors can
  verify their setup with one command.
- **5-tier rating scale** (Buy / Overweight / Hold / Underweight / Sell) used
  consistently by Research Manager, Portfolio Manager, signal processor, and
  the memory log; Trader keeps 3-tier (Buy / Hold / Sell) since transaction
  direction is naturally ternary.
- **Pytest fixtures** — lazy LLM client imports plus placeholder API keys so
  the test suite runs cleanly without credentials. (#588)

### Changed

- **`backend_url` default is now `None`** rather than the OpenAI URL. Each
  provider client falls back to its native default. The previous default
  leaked the OpenAI URL into non-OpenAI clients (e.g. Gemini), producing
  malformed request URLs for Python users who switched providers without
  overriding `backend_url`. The CLI flow is unaffected.
- All file I/O passes explicit `encoding="utf-8"` so Windows users no longer
  hit `UnicodeEncodeError` with the cp1252 default. (#543, #550, #576)
- Cache and log directories moved to `~/.tradingagents/` to resolve Docker
  permission issues. (#519)
- `SignalProcessor` reads the rating from the Portfolio Manager's rendered
  markdown via a deterministic heuristic — no extra LLM call.
- OpenAI structured-output calls default to `method="function_calling"` to
  avoid noisy `PydanticSerializationUnexpectedValue` warnings emitted by
  langchain-openai's Responses-API parse path. Same typed result, no warnings.

### Fixed

- Empty memory no longer triggers fabricated past-lessons in agent prompts;
  the memory-log redesign makes this structurally impossible since only the
  Portfolio Manager consults memory and only when entries exist. (#572)
- Tool-call logging processes every chunk message, not just the last one, and
  memory score normalization handles empty score arrays. (#534, #531)

### Removed

- `FinancialSituationMemory` (the per-agent BM25 system) and the dead
  `reflect_and_remember()` plumbing; subsumed by the persistent decision log.
- Hardcoded Google endpoint that caused 404 when `langchain-google-genai`
  changed its API path. (#493, #496)

### Contributors

Thanks to everyone who shaped this release through code, design, and reports:

- [@claytonbrown](https://github.com/claytonbrown) — checkpoint resume (#594), test fixtures (#588), design feedback on cost tracking (#582) and structured validation (#583)
- [@Bcardo](https://github.com/Bcardo) — memory-log redesign (#579), empty-memory hallucination report (#572), encoding fix proposal (#570)
- [@voidborne-d](https://github.com/voidborne-d) — memory persistence design (#564), portfolio manager state fix (#503)
- [@mannubaveja007](https://github.com/mannubaveja007) — structured-output feature request (#434)
- [@kelder66](https://github.com/kelder66) — RAM-only memory issue (#563)
- [@Gujiassh](https://github.com/Gujiassh) — tool-call logging fix (#534), test stub PR (#533)
- [@iuyup](https://github.com/iuyup) — memory score normalization fix (#531)
- [@kaihg](https://github.com/kaihg) — Google base_url fix (#496)
- [@32ryh98yfe](https://github.com/32ryh98yfe) — Gemini 404 report (#493)
- [@uppb](https://github.com/uppb) — OpenRouter dynamic model selection (#482)
- [@guoz14](https://github.com/guoz14) — OpenRouter limited-model report (#337)
- [@samchenku](https://github.com/samchenku) — indicator name normalization (#490)
- [@JasonOA888](https://github.com/JasonOA888) — y_finance pandas import fix (#488)
- [@tiffanychum](https://github.com/tiffanychum) — stale import cleanup (#499)
- [@zaizou](https://github.com/zaizou) — Docker permission issue (#519)
- [@Stosman123](https://github.com/Stosman123), [@mauropuga](https://github.com/mauropuga), [@hotwind2015](https://github.com/hotwind2015) — Windows encoding bug reports (#543, #550, #576)
- [@nnishad](https://github.com/nnishad), [@atharvajoshi01](https://github.com/atharvajoshi01) — encoding fix proposals (#568, #549)

## [0.2.3] — 2026-03-29

### Added

- **Multi-language output** for analyst reports and final decisions, with a
  CLI selector. Internal agent debate stays in English for reasoning quality. (#472)
- **GPT-5.4 family models** in the default catalog, with deep/quick model split.
- **Unified model catalog** as a single source of truth for CLI options and
  provider validation.

### Changed

- `base_url` is forwarded to Google and Anthropic clients so corporate proxies
  work consistently across providers. (#427)
- Standardised the Google `api_key` parameter to the unified `api_key` form.

### Fixed

- Backtesting fetchers no longer leak look-ahead data when `curr_date` is in
  the middle of a fetched window. (#475)
- Invalid indicator names from the LLM are caught at the tool boundary instead
  of crashing the run. (#429)
- yfinance news fetchers respect the same exponential-backoff retry as price
  fetchers. (#445)

### Contributors

- [@ahmedk20](https://github.com/ahmedk20) — multi-language output (#472)
- [@CadeYu](https://github.com/CadeYu) — model catalog typing (#464)
- [@javierdejesusda](https://github.com/javierdejesusda) — unified Google API key parameter (#453)
- [@voidborne-d](https://github.com/voidborne-d) — yfinance news retry (#445)
- [@kostakost2](https://github.com/kostakost2) — look-ahead bias report (#475)
- [@lu-zhengda](https://github.com/lu-zhengda) — proxy/base_url support request (#427)
- [@VamsiKrishna2021](https://github.com/VamsiKrishna2021) — invalid indicator crash report (#429)

## [0.2.2] — 2026-03-22

### Added

- **Five-tier rating scale** (Buy / Overweight / Hold / Underweight / Sell)
  introduced for the Portfolio Manager.
- **Anthropic effort level** support for Claude models.
- **OpenAI Responses API** path for native OpenAI models.

### Changed

- `risk_manager` renamed to `portfolio_manager` to match the role description
  shown in the CLI display.
- Exchange-qualified tickers (e.g. `7203.T`, `BRK.B`) preserved across all
  agent prompts and tool calls.
- Process-level UTF-8 default attempted for cross-platform consistency
  (note: this approach did not actually take effect; replaced in v0.2.4 with
  explicit per-call `encoding="utf-8"` arguments).

### Fixed

- yfinance rate-limit errors are retried with exponential backoff. (#426)
- HTTP client SSL customisation is supported for environments that need
  custom certificate bundles. (#379)
- Report-section writes handle list-of-string content gracefully.

### Contributors

- [@CadeYu](https://github.com/CadeYu) — exchange-qualified ticker preservation (#413)
- [@yang1002378395-cmyk](https://github.com/yang1002378395-cmyk) — HTTP client SSL customisation (#379)

## [0.2.1] — 2026-03-15

### Security

- Patched `langchain-core` vulnerability (LangGrinch). (#335)
- Removed `chainlit` dependency affected by CVE-2026-22218.

### Added

- `pyproject.toml` build-system configuration; the project now installs via
  modern packaging tooling.

### Removed

- `setup.py` — dependencies consolidated to `pyproject.toml`.

### Fixed

- Risk manager reads the correct fundamental report source. (#341)
- All `open()` calls receive an explicit UTF-8 encoding (initial pass).
- `get_indicators` tool handles comma-separated indicator names from the LLM. (#368)
- `Propagation` initialises every debate-state field so risk debaters never
  see missing keys.
- Stock data parsing tolerates malformed CSVs and NaN values.
- Conditional debate logic respects the configured round count. (#361)

### Contributors

- [@RinZ27](https://github.com/RinZ27) — `langchain-core` security patch (#335)
- [@Ljx-007](https://github.com/Ljx-007) — risk manager fundamental-report fix (#341)
- [@makk9](https://github.com/makk9) — debate-rounds config issue (#361)

## [0.2.0] — 2026-02-04

This is the largest release since the initial public version. The framework
moved from single-provider to a multi-provider architecture and grew several
production-ready surfaces.

### Added

- **Multi-provider LLM support** (OpenAI, Google, Anthropic, xAI, OpenRouter,
  Ollama) via a factory pattern, with provider-specific thinking configurations.
- **Alpha Vantage** integration as a configurable primary data provider, with
  yfinance as a community-stability fallback.
- **Footer statistics** in the CLI: real-time tracking of LLM calls, tool
  calls, and token usage via LangChain callbacks.
- **Post-analysis report saving** — the framework writes per-section markdown
  files (analyst reports, debate transcripts, final decision) when a run
  completes.
- **Announcements panel** — fetches updates from `api.tauric.ai/v1/announcements`
  for the CLI welcome screen.
- **Tool fallbacks** so a single vendor outage does not stop the pipeline.

### Changed

- Risky / Safe risk debaters renamed to **Aggressive / Conservative** for
  consistency with the displayed agent labels.
- Default data vendor switched to balance reliability and quota across
  community deployments.
- Ollama and OpenRouter model lists updated; default endpoints clarified.

### Fixed

- Analyst status tracking and message deduplication in the live display.
- Infinite-loop guard in the agent loop; reflection and logging hardened.
- Various data-vendor implementation bugs and tool-signature mismatches.

### Contributors

This release is the first with substantial outside contributions; many community
PRs from late 2025 also landed here.

- [@luohy15](https://github.com/luohy15) — Alpha Vantage data-vendor integration (#235)
- [@EdwardoSunny](https://github.com/EdwardoSunny) — yfinance fetching optimisations (#245)
- [@Mirza-Samad-Ahmed-Baig](https://github.com/Mirza-Samad-Ahmed-Baig) — infinite-loop guard, reflection, and logging fixes (#89)
- [@ZeroAct](https://github.com/ZeroAct) — saved results path support (#29)
- [@Zhongyi-Lu](https://github.com/Zhongyi-Lu) — `.env` gitignore (#49)
- [@csoboy](https://github.com/csoboy) — local Ollama setup (#53)
- [@chauhang](https://github.com/chauhang) — initial Docker support attempt (#47, later reverted; the merged Docker support shipped in v0.2.4)

## [0.1.1] — 2025-06-07

### Removed

- Static site assets that had been bundled with v0.1.0; the public site now
  lives separately.

## [0.1.0] — 2025-06-05

### Added

- **Initial public release** of the TradingAgents multi-agent trading
  framework: market / sentiment / news / fundamentals analysts; bull and bear
  researchers; trader; aggressive, conservative, and neutral risk debaters;
  portfolio manager. LangGraph orchestration, yfinance data, per-agent
  BM25 memory, single-provider OpenAI integration, interactive CLI.

[0.2.4]: https://github.com/TauricResearch/TradingAgents/compare/v0.2.3...v0.2.4
[0.2.3]: https://github.com/TauricResearch/TradingAgents/compare/v0.2.2...v0.2.3
[0.2.2]: https://github.com/TauricResearch/TradingAgents/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/TauricResearch/TradingAgents/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/TauricResearch/TradingAgents/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/TauricResearch/TradingAgents/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/TauricResearch/TradingAgents/releases/tag/v0.1.0
