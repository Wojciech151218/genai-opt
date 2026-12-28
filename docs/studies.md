# Running studies

`experiments/study/` runs comparisons between evaluation methods, keeps everything
needed to reproduce them, and can re-decide a finished run under another method
**without calling a model**.

```bash
python -m experiments.study run --config experiments/study/configs/offline.json
python -m experiments.study estimate --config experiments/study/configs/pilot.json
python -m experiments.study replay --config experiments/study/configs/offline.json --policy bounded
python -m experiments.study report --study-id offline
```

## Configuration

One JSON file (see `configs/offline.json`) holds the task (`haiku` or `synthetic`), the
backend (`fake` or `openai`), population, iterations, seeds, the variants (policy,
replacement, `k`, policy parameters, repeats per case), the optimisation budget, a
separate budget for the final evaluation, and a price snapshot. A paid backend is
refused without a budget and prices. `pilot.json` ships with every limit set to zero, so
it cannot spend anything until the team fills in its numbers.

## What a run leaves

`.checkpoints/studies/<study_id>/<run_id>/` contains `manifest.json` (code SHA, Python and
package versions, model, seed, policies, limits, prices, panel fingerprints, config hash),
`run.db` (engine checkpoints, readable by the history panel), `events.jsonl`,
`trials.csv` (one row per sample stage with its tokens and cost), `generations.json`
(parents, offspring, survivors) and `summary.json`.

Running the same configuration again **resumes** an unfinished run and **skips** a finished
one. A changed configuration is refused; `--new-trial` starts `<run_id>-t2` beside the old
run. Held-out evaluation picks the winner on validation, then scores only that prompt on
the test panel; the best seed prompt gets the same treatment as a baseline.

## Protocol safeguards

* **Pairing and order.** Runs are paired by seed; within a seed the variants are shuffled
  with `order_seed`, and the order used is written to `run_order.json`.
* **Winners before test.** With `freeze_before_test`, a run stops after validation and
  stores its winner. `finalize` first checks that every planned run is finished, writes
  `frozen_winners.json` once with a content hash, and only then scores the frozen winners on
  the test panel. A later change of any winner is refused, so nothing is re-selected after
  test data has been seen.
* **Same budget.** A shared `budget` in the configuration applies to every variant; the
  summary reports `stop_reason` and `iterations_done`, so a method that spends its budget on
  extra samples is visible as having completed fewer generations
  (`configs/block_c_offline.json`).

### Before a paid pilot

The team fills in, in the configuration: total limit, pilot limit, unit, models and
versions, input and output prices (`prices`, `simulated: false`), and a separate
`final_budget`. Use `estimate` first; it is an upper-limit prediction. The pilot has its own
cases and seeds, and its results are never added to the main series.

## Analysis

`python -m experiments.study analyze --study-id <id> --baseline full --delta 3` pairs runs by
seed and reports, per method: the quality difference against the baseline with a percentile
bootstrap interval and **every** individual difference, the cost saving
`100 x (1 - cost_method / cost_baseline)` (only for a positive baseline cost), call counts by
role for optimisation and final evaluation, the validation-minus-test gap, and a verdict.
Quality is called *within tolerance* only when the lower bound of the interval lies above
`-delta`; a missing difference proves nothing, and with fewer than five paired runs the
interval carries a precision warning. For the TOP-K question it lists, from the replays, the
number of comparisons, incomplete generations, TOP-K mismatches and the share of judge calls
skipped. Seeds missing from either side of a pair are left out and named.

## Replay

Replay loads the full table of candidate × case × sample of a finished run and re-decides
every generation on the *same* parents and offspring. The policy sees only the samples it
asks for. The report gives the survivors it would choose, the mismatches against the full
run's survivors, and the cost it would have caused. A sample the run never took makes the
generation *incomplete*; it is counted, not guessed. Replay does not explore the offspring a
different decision would have produced, and it uses no network.

## Rehearsal and failure injection

`OfflineChatModel` can also drop usage metadata (`report_usage=False`), fail parsing for
chosen schemas (`parse_failures=["HaikuEvaluation"]`) and cancel after a number of calls
(`cancel_after`). `tests/integration/test_rehearsal.py` uses them to check that missing
usage stays *unknown* rather than zero, that a failed or cancelled trial is recorded and the
run can be resumed, that a budget stop keeps the last complete generation, that ties at the
survivor boundary are decided like full evaluation, and that the history database agrees with
`trials.csv` (a skipped candidate has status `pruned` and no fitness, never 0).

## Simulated versus paid

The `fake` backend is a scripted, deterministic model whose replies depend on prompt, case
and sample number. Its tokens and dollars are **simulated** (`price_source` says so in every
file) and only check the software. `estimate` is a conservative prediction, not a
measurement: it assumes every response is judged and nothing is skipped.

::: experiments.study.runner
::: experiments.study.replay
