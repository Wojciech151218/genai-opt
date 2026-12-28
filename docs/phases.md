# Iteration Phases

An iteration is not one indivisible step. The engine splits it into five phases
and executes exactly one per call to `Engine.step()`.

## The five phases

| Order | Phase | What happens |
|-------|-------|--------------|
| 1 | `EVALUATE_POPULATION` | Invoke and score the current genomes selected by the evaluation policy. |
| 2 | `REPRODUCE` | Parents are selected and crossed over into an offspring generation. |
| 3 | `MUTATE` | The mutation policy is applied to those offspring. |
| 4 | `EVALUATE_OFFSPRING` | Apply the same evaluation policy to the offspring. |
| 5 | `REPLACE` | The replacement policy chooses survivors and the iteration counter advances. |

The phase stored in the engine's state is always the *next* one to execute, which
is what makes a checkpoint safe to resume without repeating completed work.

## `run()` versus `step()`

`run()` is the ordinary entry point. It owns the event loop, loops until the
convergence criterion is satisfied, and returns the final population:

```python
population = engine.run()
```

Because it calls `asyncio.run()` internally, it cannot be used from inside a
running event loop. In a notebook, a web handler, or any other async context,
drive `step()` yourself instead:

```python
while engine._state.phase is not IterationPhase.EVALUATE_POPULATION or not engine.convergence_criterion(
    engine.population, engine.iteration
):
    metadata = await engine.step()
```

Driving `step()` directly is also how you interleave the engine with your own
work: it returns the metadata for the phase that just ran, so you can inspect
fitness, token usage and cost after each one and stop early on your own terms.

## Choosing an evaluation policy

`Engine` and `ExperimentBuilder` accept `evaluation_policy=`. The default,
`FullEvaluation()`, samples every genome in both evaluation phases. With
`ReuseEvaluation()`, a genome needs both the stored invocation and its fitness
to skip work. A score of zero counts. A new invocation invalidates the previous
score, and children start without their parents' results.

```python
from experiments.simple_experiment import build_simple_experiment
from genai_opt.optimizer_engine import ReuseEvaluation

builder = build_simple_experiment(population_size=8, iterations=3)
builder.evaluation_policy = ReuseEvaluation()
engine = builder.build()
```

For eight new children per iteration, this schedules 8 initial evaluations and
3 × 8 offspring evaluations instead of 3 × (8 + 8). These are **32 versus 48
invoke/evaluate pairs**, not API call counts. For example, a local validator
may reject a response before a judge is called.

`reuse_evaluations=True` remains shorthand for `ReuseEvaluation()`. Passing it
alongside a different policy raises `ValueError`. The two `Population` evaluation
methods also accept `evaluation_policy=` and retain `skip_evaluated=True` as
their shorthand. Skipped genomes emit no operations.

Reuse keeps a single sample, which may be unusually good or bad for stochastic
models. The caller must ensure the task, model and scoring setup are unchanged,
including when resuming a checkpoint. Use full evaluation if they have changed.

### Bounded evaluation

`BoundedEvaluation` extends reuse with early elimination for μ+λ survivor
selection (`truncation_replacement(k)`). A genome that declares
`fitness_range = (low, high)` and evaluates in stages (one case per stage, see
`experiments/case_panel.py`) always knows its *upper bound* `U`, the best final
fitness it could still reach. Offspring are advanced in batches, highest `U`
first. When `U` is strictly below `T`, the k-th best complete fitness so far,
the genome cannot reach the survivors and is marked `PRUNED`; it is never
given a fitness. A tie is not pruned.

The guarantee is narrow: for fixed stage scores the survivors and their fitness
equal those of full evaluation. It holds only when the declared range is
correct (out-of-range scores raise), only for the `truncation_replacement`
rule, and not for the initial population, which has no one to compete with. With
any other replacement policy, or a genome without a range, nothing is pruned.
Savings depend on how tight the range is: a wide range keeps `U` high.

### Adaptive repeats

`AdaptiveEvaluation` is a separate method for stochastic scores; it does not
combine with `BoundedEvaluation` and gives **no** guarantee of the same TOP-K.
Every candidate gets one sample per case of the shared panel. With
`truncation_replacement(k)` the policy then looks at the boundary between the k-th
and the (k+1)-th mean score and gives one more sample of the same case to each
genome (parents included) that is within `window` points plus its standard error of
that boundary. The best `leader_count` genomes get at least `leader_min_samples` of
every case. No case is sampled more than `max_samples` times, a phase runs at most
`max_rounds` rounds and optionally `max_extra_samples` extra samples. The standard
error pools the within-case variance of repeated samples and never assumes zero
variance after a single one. Each extra sample records why it was taken
(`reason`, score, boundary, standard error), in its trial and in the policy's
`decisions`. The control is a panel with uniform `repeats` and `ReuseEvaluation`.

To implement `EvaluationPolicy`, provide `plan(genomes)` returning the subset
to sample, without mutating the input. Include every genome missing a usable
result. `Population` runs the plan concurrently and streams completed operations
to the engine. The policy is called once per evaluation phase, even if it selects
no work.

## Convergence is only checked between iterations

The convergence criterion is consulted at the top of an iteration, when the next
phase is `EVALUATE_POPULATION`. A criterion that becomes true midway through an
iteration therefore takes effect once the remaining phases have finished, so a
generation is never left half-built.

To stop sooner than that, pause the run through an
[experiment controller](api.md#experiment-control), which takes effect before the
next phase begins.
