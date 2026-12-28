# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased

### Added

- Optional `reuse_evaluations=True` for `Engine` and `ExperimentBuilder` to skip
  invoking and evaluating genomes that already have both a stored invocation
  result and fitness. The default remains `False`.
- Configurable replacement policies: generational replacement (the default),
  elitist replacement, and μ+λ truncation replacement.
- `EvaluationPolicy`, `FullEvaluation` and `ReuseEvaluation` for scheduling
  both evaluation phases through `Engine`, `ExperimentBuilder` or `Population`.

- Stable `genome_id`, `parent_ids`, operator and generation for every candidate,
  exposed through checkpoints, SQLite history and the WebSocket stream.
- `EvaluationContext` and `RunProgress`: a versioned checkpoint state (random
  generator, policy state, per-sample `Trial` history) that refuses to resume
  under a different task, model, judge or rubric. Legacy checkpoints stay readable
  and are re-scored before use.
- `ProviderCall`, `PriceBook` and `UsageSummary`: every provider attempt is
  recorded by role with tokens, USD cost and completeness flags; phase reports add
  `wall_clock_seconds` next to the summed operation time.
- `ExperimentBudget` and `BudgetManager`: call, token, cost and concurrency limits
  enforced by reserving before dispatch (`tracked_ainvoke` / `tracked_invoke`),
  with per-split allocations. A budget stop keeps the last complete generation.
- `BoundedEvaluation`: with μ+λ truncation replacement, stops evaluating an
  offspring as soon as its upper bound is strictly below the k-th best complete
  fitness. Genomes declare a `fitness_range` and may evaluate in stages;
  eliminated genomes get the `PRUNED` status and a `PruneRecord`, never a score.
- `AdaptiveEvaluation`: after one sample per case, gives extra samples of the same
  case to the candidates near the survivor boundary and to the leader, within
  per-case, per-phase and budget limits, and records the reason for each one. Panel
  genomes can take extra samples; fitness stays the equal-weight mean of case means.
- `experiments/study`: configuration, a runner with manifests and resumption,
  held-out evaluation, an offline scripted model, replay of a finished run under
  another evaluation policy without any model call, cost estimates, and CSV/SVG
  reports (`python -m experiments.study run|estimate|replay|report`).
- Study protocol safeguards: reproducible shuffled run order within each seed,
  and `freeze_before_test` with a `finalize` command that freezes every winner with a hash
  before any test case is scored.
- `python -m experiments.study analyze`: paired quality differences with bootstrap
  intervals, savings, tolerance verdicts, validation-test gap and TOP-K agreement.
- `Engine.run_async()` as the public way to run inside an event loop.
- Example `experiments/case_panel.py` (fixed case panel, repeats averaged within a
  case and cases weighted equally, service errors never counted as zero) and
  `experiments/syllables.py` (CMU dictionary with a spelling fallback).

### Changed

- The synthetic-transactions fitness is `D + J`: a free local part `D` in [0, 70]
  and a judge part `J` in [0, 30]; both are exported as diagnostics, the judge is
  routed through the usage accounting, and `build_synthetic_panel_experiment`
  scores scenario panels in two stages (local, then judge) so `BoundedEvaluation`
  can skip a judge call with `U = D + 30`. Scenario families are split into
  train, validation and test; the haiku example has 10/5/15 themes.
- The haiku example scores 0-100: a weighted rubric (poetic quality 40%, cultural
  relevance 30%, theme fit 20%, originality 10%) given the topic, and a wrong
  syllable pattern scores 0 without calling the judge. The optional `haiku` extra
  installs `cmudict`.

### Fixed

- Reuse now requires a stored invocation and its fitness. Resampling invalidates
  the old score, and copied offspring no longer inherit a parent's result.
- The haiku runner reuses the checkpointed theme instead of drawing a new one when
  a run is resumed. SQLite connections are closed after every query.
- **Database Explorer analytics charts.** Added an `Inspector` / `Analytics` mode
  toggle and five interactive, dependency-free SVG charts (`Fitness Convergence`,
  `Token Usage`, `Phase Duration`, `Population Distribution`, and
  `Efficiency Curve`) synchronized with the checkpoint timeline across both
  dashboard styles and themes.
- **Analytics ZIP export.** Added an `Export ZIP` action in `Database Explorer`
  that downloads `<experiment_id>.zip` with standalone `.svg` files (`svg/`) and
  `.csv` datasets (`csv/`) for all five analytics charts directly in the browser.
- **Synthetic data generation experiment (`experiments/synthetic_data_experiment.py`).**
  Evolves LLM system prompts for generating constrained, diverse synthetic
  e-commerce transaction batches with anomaly labels, evaluated via a hybrid
  fitness function combining zero-token deterministic scoring/gating with a
  structured LLM realism judge.

### Changed

- **Web dashboard frontend architecture.** Modularized the React + Vite frontend
  (`dashboard/src/`) into single-responsibility presentational components
  (`components/layout/`, `components/common/`), feature modules
  (`features/live-monitor/`, `features/database-explorer/`), custom hooks
  (`useEngineSocket`, `useDatabaseExplorer`, `useTheme`, `useStyleVariant`,
  `useToast`), centralized configuration (`constants/config.js`), formatting and
  storage helpers (`utils/`), and an `AbortController`-backed HTTP API client
  (`services/dashboardApi.js`) while preserving identical runtime behavior and
  styling (`styles/index.css`, `styles/modern-developer.css`).

## [0.3.1] - 2026-10-25

### Fixed

- CI packaging smoke no longer imports checkout-only `experiments/`; it exercises
  the public engine API from `tests/distribution/test_wheel_smoke.py`.
- Documentation and lint configuration updated for the root `experiments/` layout.
- Dashboard launcher covered by unit tests so coverage stays above the CI floor.

## [0.3.0] - 2026-10-24

Public 0.3 release: the engine and packaging baseline from the former
`release/1.0` line, plus the web dashboard, WebSocket controller, and SQLite
checkpointer. See [API stability](docs/api-stability.md) for what the public
API commits us to.

The 0.1.0 entry below described only a project scaffold and was never updated,
so this entry covers everything the library actually does.

### Added

- **Web dashboard.** Optional React UI for live experiment monitoring and a
  SQLite Database Explorer, launched via `Engine.start_dashboard()` /
  `ExperimentBuilder.start_dashboard()`.
- **WebSocket controller.** `WebSocketExperimentController` streams phases and
  operations to connected clients and accepts pause/resume commands.
- **SQLite checkpointer.** `SqliteCheckpointer` persists engine state and
  history in a local database for resume and exploration.
- **Root `experiments/` package.** Example runners live at the project root
  rather than inside the installable package.

- **Optimizer engine.** `Engine` runs a genetic algorithm over a `Population` of
  `Genome` objects. Each iteration is split into five explicit phases — evaluate
  population, reproduce, mutate, evaluate offspring, replace — which can be driven
  one at a time with `step()` or continuously with `run()`.
- **Resumable runs.** `FilesystemCheckpointer` records the engine state after
  every phase, so a run interrupted mid-iteration resumes from that phase rather
  than restarting it. This matters when a phase costs real money in LLM calls.
  `NullCheckpointer` opts out.
- **Live observation and pausing.** `ExperimentController` receives each phase,
  and each individual operation as it completes, so a slow LLM-backed generation
  is visible while it is still running. `TerminalController` implements this as a
  colored log with cooperative pause and resume on the `p` key.
- **Composable strategies.** Convergence, initial population, parent selection,
  reproduction and mutation are all injected functions, with defaults provided
  (`iteration_limited_convergence`, `cycle_seeds_initial_population_strategy`,
  `tournament_selection`, `generational_reproduction`, `random_mutation`).
  `ExperimentBuilder` assembles them into an engine.
- **Cost and token accounting.** Every LLM call is recorded as an `Operation`
  carrying token counts, duration and model metadata, aggregated per phase by
  `IterationMetadata`, so the price of a run is measurable rather than estimated.
- **Prompt optimization adapter.** `SimpleSystemPromptGenome` optimizes an LLM
  system prompt, with LLM-driven and text-level mutation, crossover and
  evaluation functions, plus `mixed_mutate_function`, which falls back to a
  simpler strategy when a mutation fails.
- **Example experiments.** `FloatGenome` for a dependency-free numeric run, and a
  haiku experiment that optimizes a prompt against an LLM judge.
- **`TerminalLoggerMetricsCollector`**, a standalone helper for summarizing
  collected metadata. It is documented as optional and is not called by the
  engine; `ExperimentController` is the engine-invoked reporting hook.
- **Typed public API.** The package ships `py.typed`, so the generic engine
  annotations reach type checkers in consuming projects.

### Changed

- Python 3.11 is now the minimum supported version, down from 3.13. Nothing in
  the library needed 3.13; the only blockers were PEP 695 type-alias and generic
  syntax, now written as `TypeAlias` and `TypeVar`. The test suite runs on 3.11,
  3.12 and 3.13.
- Documentation is generated from docstrings, and undocumented public API now
  fails the lint step, so the reference cannot drift from the code.

### Fixed

- `import genai_opt.experiments.simple_experiment` raised `ModuleNotFoundError`
  on Windows, because `TerminalController` imported `termios` and `tty` at module
  scope. Key reading now goes through a `KeyReader` chosen at runtime, with POSIX,
  Windows and no-op backends that import their platform modules lazily. The
  no-op backend also covers non-interactive stdin, so runs in CI and notebooks no
  longer depend on terminal behavior.
- `TerminalController` leaked its keypress listener task and left the terminal in
  cbreak mode, since `setup()` had no counterpart. `ExperimentController.teardown()`
  now exists and the engine calls it in a `finally`, so the terminal is restored
  even when a run fails.
- The terminal was reconfigured twice per 50 ms poll; cbreak mode is now entered
  once per run.
- A corrupt or unrecognized checkpoint raised an unclear error or, worse, could
  be misread. Checkpoint loading now rejects malformed payloads, unknown genome
  types and unrecognized phases with an explicit message, so a broken checkpoint
  fails loudly rather than silently discarding a run's progress.

### Removed

- `EngineConfig`, a mutable global singleton that nothing imported and whose only
  field was never read. Removed rather than frozen into the public API.

## [0.1.0] - 2026-07-01

### Added

- Initial project scaffold
