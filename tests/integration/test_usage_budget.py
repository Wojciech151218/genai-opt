"""End-to-end budget and reporting checks using deterministic offline calls."""

import asyncio
import json
from decimal import Decimal
from types import SimpleNamespace

import pytest
from experiments.haiku_experiment import (
    HaikuOutput,
    build_haiku_experiment,
    build_haiku_task_message,
    haiku_checkpoint_restore_context,
)
from langchain_core.exceptions import OutputParserException

from fakes import MALFORMED_HAIKU, FakeChatModel
from genai_opt.optimizer_engine import (
    BudgetExceeded,
    BudgetLimits,
    ExperimentBudget,
    ModelPrice,
    NullExperimentController,
    PriceBook,
    SqliteCheckpointer,
)

PRICES = PriceBook(
    version="test", effective_date="2026-01-01", rates={"fake-model": ModelPrice(input_usd=1, output_usd=2)}
)


def _make(path, budget=None, model=None, prices=PRICES, backend="sqlite", population=2, iterations=1, reuse=False):
    llm = model or FakeChatModel()
    task = build_haiku_task_message("winter")
    builder = build_haiku_experiment(
        llm,
        shared_task=task,
        iterations=iterations,
        population_size=population,
        mutation_rate=1,
        reuse_evaluations=reuse,
        budget=budget,
        prices=prices,
        checkpoint_dir=path if backend == "file" else None,
    )
    builder.experiment_controller = NullExperimentController()
    if backend == "sqlite":
        builder.checkpointer = SqliteCheckpointer(path, restore_context=haiku_checkpoint_restore_context(llm, task))
    return builder.build()


def test_exact_limit_and_all_roles_match_sqlite(tmp_path):
    engine = _make(tmp_path / "run", ExperimentBudget(max_calls=12))
    engine.run()
    ledger = engine.budget_manager
    assert engine.iteration == 1 and not engine.progress.stop_reason
    assert ledger.summary().calls == 12
    assert ledger.summary().cost_usd == Decimal("0.000300")
    assert ledger.summary().tokens_in == 132 and ledger.summary().tokens_out == 84
    assert {role: ledger.summary(role).calls for role in ("generation", "judge", "mutation", "crossover")} == {
        "generation": 4,
        "judge": 4,
        "mutation": 2,
        "crossover": 2,
    }
    report = engine.checkpointer.list_experiments()[0]
    assert report.provider_call_count == 12 and report.cost_complete and report.usage_complete
    assert report.total_cost == pytest.approx(0.0003) and report.total_tokens == 216
    checkpoints = engine.checkpointer.list_checkpoints()
    details = [engine.checkpointer.get_checkpoint(cp.id) for cp in checkpoints]
    assert [c for d in details for c in d.provider_calls] == engine.progress.calls
    assert all(
        c.operation_id in {op.id for op in detail.operations} for detail in details for c in detail.provider_calls
    )
    assert all(d.wall_clock_seconds is not None for d in details)
    assert details[-1].population[0].parent_ids == [details[1].offspring_population[0].id]
    assert details[-1].population[0].operator_name == "mutation"


def test_local_rejection_reuse_and_unknown_price(tmp_path):
    model = FakeChatModel(replies={HaikuOutput: MALFORMED_HAIKU})
    engine = _make(tmp_path / "run", model=model, prices=None, iterations=2, reuse=True)
    engine.run()
    checkpoints = engine.checkpointer.list_checkpoints()
    assert checkpoints[0].local_count == checkpoints[0].complete_count == 2
    assert checkpoints[5].reused_count == 2 and checkpoints[5].usage.calls == 0
    assert engine.budget_manager.summary("judge").calls == 0
    assert not engine.checkpointer.list_experiments()[0].cost_complete
    assert all(c.cost_usd is None for c in engine.progress.calls)
    assert all(t.score == 0 and not t.diagnostics["valid_structure"] for t in engine.progress.trials)


def test_charged_parse_error_preserved_before_exception(tmp_path):
    model = FakeChatModel(parsing_error=OutputParserException("not JSON"))
    engine = _make(tmp_path / "run", model=model, population=1)
    with pytest.raises(OutputParserException):
        engine.run()
    checkpoint = engine.checkpointer.get_checkpoint(1)
    assert checkpoint.provider_calls[0].status == "parse_error"
    assert checkpoint.usage.calls == 1 and checkpoint.total_tokens == 18 and checkpoint.interrupted_count == 1
    assert engine.progress.trials[0].score is None
    assert checkpoint.provider_calls[0].operation_id == engine.progress.trials[0].invocation_id


@pytest.mark.parametrize("backend", ["sqlite", "file"])
@pytest.mark.parametrize("cap", [4, 5, 7, 9, 11, 13])
def test_partial_generation_does_not_replace_or_reset_spending_on_resume(tmp_path, backend, cap):
    path = tmp_path / "run"
    budget = ExperimentBudget(max_calls=cap, max_concurrency=2)
    engine = _make(path, budget, backend=backend, iterations=2)
    expected = [g.genome_id for g in engine.population.population]
    engine.run()
    assert engine.iteration == (1 if cap >= 12 else 0)
    if cap < 12:
        assert [g.genome_id for g in engine.population.population] == expected
    assert engine.progress.stop_reason == "max_calls"
    assert len(engine.progress.calls) == cap
    assert all(g.has_complete_evaluation for g in engine.population.population)
    resumed = _make(path, budget, backend=backend, iterations=2).from_checkpoint()
    resumed.run()
    assert resumed.budget_manager.summary() == engine.budget_manager.summary()
    assert resumed.progress.calls == engine.progress.calls
    assert resumed.population.to_json() == engine.population.to_json()
    if backend == "file":
        assert json.loads((path / "checkpoint_meta.json").read_text())["stop_reason"] == "max_calls"
    else:
        assert engine.checkpointer.list_experiments()[0].provider_call_count == cap


@pytest.mark.parametrize(
    ("limits", "reason"),
    [
        ({"max_calls": 0}, "max_calls"),
        ({"max_tokens": 20}, "max_tokens"),
        ({"max_cost_usd": "0.000030"}, "max_cost_usd"),
    ],
)
def test_first_call_refused_before_dispatch(tmp_path, limits, reason):
    engine = _make(tmp_path / "db", ExperimentBudget(input_bounds={"fake-model": 11}, **limits))
    with pytest.raises(BudgetExceeded, match=reason):
        engine.run()
    assert not engine.progress.has_complete_population and not engine.progress.calls


@pytest.mark.parametrize(
    ("limits", "model", "prices", "reason"),
    [
        (ExperimentBudget(max_cost_usd=1, input_bounds={"fake-model": 11}), FakeChatModel(), None, "price"),
        (ExperimentBudget(max_tokens=200), FakeChatModel(), PRICES, "input_bounds"),
        (ExperimentBudget(max_calls=1), FakeChatModel(max_retries=1), PRICES, "max_retries"),
    ],
)
def test_refuse_unknown_hard_limit(tmp_path, limits, model, prices, reason):
    engine = _make(tmp_path / "db", limits, model, prices)
    with pytest.raises(BudgetExceeded, match=reason):
        engine.run()
    assert not engine.progress.calls


def test_settlement_releases_unused_reservations_and_resume_charges_only_new_calls(tmp_path):
    # Call 1 reserves 21 tokens/$31 per million but actually uses 18/$25 per million.
    path = tmp_path / "db"
    budget = ExperimentBudget(max_cost_usd="0.000056", max_tokens=39, input_bounds={"fake-model": 11})
    engine = _make(path, budget, population=1)
    asyncio.run(engine.step())
    assert engine.budget_manager.summary().calls == 2
    resumed = _make(path, budget, population=1).from_checkpoint()
    resumed.run()
    assert resumed.progress.stop_reason == "max_tokens" and resumed.budget_manager.summary().calls == 2
    assert resumed.checkpointer.list_experiments()[0].total_tokens == 36
    with pytest.raises(ValueError, match="budget"):
        _make(path, ExperimentBudget(max_calls=100), population=1).from_checkpoint()


def test_partitioned_budget_cannot_spend_the_test_allocation(tmp_path):
    with pytest.raises(ValueError, match="allocations"):
        ExperimentBudget(max_calls=2, allocations={"train": BudgetLimits(max_calls=3)})
    budget = ExperimentBudget(
        max_calls=10,
        allocations={
            "train": BudgetLimits(max_calls=4),
            "validation": BudgetLimits(max_calls=2),
            "test": BudgetLimits(max_calls=4),
        },
    )
    engine = _make(tmp_path / "db", budget)
    engine.run()
    assert len(engine.progress.calls) == 4 and engine.progress.stop_reason == "max_calls"


def test_phase_clock_is_not_sum_of_operation_times(tmp_path, monkeypatch):
    from genai_opt.optimizer_engine import engine as engine_module

    engine = _make(tmp_path / "db")
    ticks = iter([1.0, 1.25])
    monkeypatch.setattr(engine_module, "time", SimpleNamespace(perf_counter=lambda: next(ticks)))
    metadata = asyncio.run(engine.step())
    assert metadata.wall_clock_seconds == 0.25
    assert metadata.total_duration_seconds == sum(op.duration_seconds for op in metadata.operations)
