# LLM Credentials and Cost

The engine itself never talks to a model. Only LLM-backed genomes do, which means
credentials and spend are properties of the experiment you configure rather than
of the library.

## Supplying credentials

Three options, in the order they are consulted:

1. **Pass a configured model.** Build the chat model yourself and hand it to the
   experiment. This is the clearest option and the only one that works for
   providers other than the default.

```python
from experiments.haiku_experiment import build_haiku_experiment

engine = build_haiku_experiment(my_chat_model, iterations=3).build()
```

2. **Pass a key explicitly.** `run_haiku_experiment(api_key=...)` forwards it to
   the model factory.

3. **Set the environment variable.** `OPENAI_API_KEY` is read from the environment,
   falling back to a `.env` file in the repository root. Existing environment
   variables win over the file, so an exported key is never overridden.

If no key can be found, `create_llm` raises `RuntimeError` immediately rather than
letting the run fail partway through with a provider error.

## Keeping keys out of the repository

- `.env` is listed in `.gitignore`. Keep it that way.
- Checkpoints never contain credentials: only the model name and generation
  settings are stored, and the key is re-supplied when the model is rebuilt.
- Nothing in the library writes to `.env` or logs a key. The terminal controller
  prints model names, never credentials.

## What an iteration costs

Each iteration of an LLM-backed experiment makes roughly:

| Phase | Model calls |
|-------|-------------|
| Evaluate population | one invocation plus one evaluation per genome |
| Reproduce | one crossover per child |
| Mutate | one mutation per selected offspring |
| Evaluate offspring | one invocation plus one evaluation per offspring |

So with `population_size=8` and `mutation_rate=0.35`, a single iteration is on the
order of 40 model calls. The controls that matter are `iterations` (a hard bound on
total spend), `population_size` (per-iteration width) and `mutation_rate`.

Both LLM-backed example experiments gate their judge calls in code before spending
tokens: the haiku experiment rejects poems that break 5-7-5 syllable structure,
and the synthetic data experiment skips the realism judge both when a batch fails
structural checks and when its 70-point deterministic score falls below the judge
threshold (`52.0`), while enabling `reuse_evaluations=True` so already-evaluated
survivors are not re-invoked across iterations.

## Tracking spend

Every operation carries an
[`LLMMetadata`](api.md#genai_opt.optimizer_engine.operation) record with token
counts and the model name, extracted automatically from the provider's response.
`IterationMetadata` aggregates these into `total_tokens`, `total_cost` and
`total_duration_seconds`, and `tokens_by_kind` breaks usage down by operation.

Supply a versioned `PriceBook` to the builder for automatic USD pricing per
million input/output tokens. `engine.budget_manager.summary()` reports measured
totals; check `usage_complete` and `cost_complete` before comparing runs.
`summary("judge")` isolates judging calls. A rejected haiku can score zero
locally without a judge call. `wall_clock_seconds` measures elapsed phase time;
`total_duration_seconds` sums operation durations including concurrent work.

`ExperimentBudget(max_calls=100, max_concurrency=2)` limits dispatches under
the tracked adapters. Disable hidden retries (`max_retries=0`). Hard token or
USD limits additionally require `input_bounds` (trusted per-model upper bounds,
including schemas), a provider-enforced `max_tokens`, and for USD, a matching
price. Custom adapters must dispatch each attempt through `tracked_invoke` or
`tracked_ainvoke`; returning metadata after a call cannot enforce a reservation.
`Engine.run()` returns the last complete population on a budget stop or raises
`BudgetExceeded` if none exists. See `engine.progress.stop_reason`. A budget
stop is terminal for that run, including after loading its checkpoint.

Both the terminal controller and the checkpoint summary report tokens and cost per
phase, so a run's usage is visible while it happens and after it finishes.

## Running without spending anything

Pass a stub chat model to `build_haiku_experiment` instead of calling
`run_haiku_experiment`. Because every genome operation is injected as a function,
no real provider is required — this is exactly how the test suite exercises the
LLM-backed paths. For engine behavior unrelated to prompts, use
`experiments.float_genome.FloatGenome` in the repository checkout, which needs
no network access at all.
