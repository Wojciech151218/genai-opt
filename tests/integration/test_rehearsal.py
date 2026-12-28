"""Dress rehearsal without a network: boundaries, failures, TOP-K checks and the history view.

Everything here uses deterministic tasks or the scripted offline model. The numbers
verify the tools; they say nothing about real language models.
"""

import asyncio
import csv
import json
import random
from decimal import Decimal

import pytest
from experiments.float_genome import FloatGenome
from experiments.haiku_experiment import build_haiku_panel_experiment, haiku_panel
from experiments.study.config import StudyConfig
from experiments.study.offline_model import OfflineChatModel
from experiments.study.runner import run_study

from fakes import FakeChatModel
from genai_opt.optimizer_engine import (
    BoundedEvaluation,
    ExperimentBudget,
    PriceBook,
    ReuseEvaluation,
    SqliteCheckpointer,
    elitist_replacement,
    truncation_replacement,
)
from genai_opt.optimizer_engine.budget.pricing import ModelPrice
from genai_opt.optimizer_engine.checkpointer import FilesystemCheckpointer
from genai_opt.optimizer_engine.convergence_criterion.convergence_criterion import iteration_limited_convergence
from genai_opt.optimizer_engine.engine import Engine
from genai_opt.optimizer_engine.engine_state import IterationPhase
from genai_opt.optimizer_engine.experiment_controller import NullExperimentController
from genai_opt.optimizer_engine.mutation_policy.mutation_policy import random_mutation
from genai_opt.optimizer_engine.population import Population
from genai_opt.optimizer_engine.reproduction_policy.parent_selection import tournament_selection
from genai_opt.optimizer_engine.reproduction_policy.reproduction_policy import ReproductionPolicy
from genai_opt.optimizer_engine.reproduction_policy.reproduction_strategy import generational_reproduction

SIZE, ITERATIONS = 6, 3
ORDER = [
    IterationPhase.EVALUATE_POPULATION,
    IterationPhase.REPRODUCE,
    IterationPhase.MUTATE,
    IterationPhase.EVALUATE_OFFSPRING,
    IterationPhase.REPLACE,
]


def _float_engine(checkpointer=None, replacement=None, policy=None):
    genomes = [FloatGenome(float(v), target=50.0) for v in range(0, SIZE * 10, 10)]
    return Engine(
        population=Population(genomes),
        convergence_criterion=iteration_limited_convergence(ITERATIONS),
        mutation_policy=random_mutation(0.5),
        reproduction_policy=ReproductionPolicy(generational_reproduction(SIZE), tournament_selection),
        checkpointer=checkpointer,
        experiment_controller=NullExperimentController(),
        replacement_policy=replacement,
        evaluation_policy=policy,
    )


def _checkpointer(kind, tmp_path):
    if kind == "filesystem":
        return FilesystemCheckpointer(tmp_path / "fs")
    return SqliteCheckpointer(tmp_path / "run.db", "rehearsal", genome=FloatGenome(0.0, target=50.0))


@pytest.mark.parametrize("kind", ["filesystem", "sqlite"])
@pytest.mark.parametrize("phases_done", range(1, 6))
def test_every_phase_boundary_resumes_in_both_checkpoint_formats(tmp_path, kind, phases_done):
    random.seed(1)
    engine = _float_engine(_checkpointer(kind, tmp_path))

    async def advance():
        for _ in range(phases_done):
            await engine.step()

    asyncio.run(advance())
    expected = ORDER[phases_done % 5]
    assert engine._state.phase is expected

    resumed = _float_engine(_checkpointer(kind, tmp_path)).from_checkpoint()
    assert resumed._state.phase is expected
    population = resumed.run()

    assert resumed.iteration == ITERATIONS and population.get_genome_count() == SIZE


@pytest.mark.parametrize("make", [lambda: elitist_replacement(2), lambda: truncation_replacement(SIZE)])
def test_replacement_policies_keep_the_population_size_and_never_lose_the_best(make):
    random.seed(2)
    engine = _float_engine(replacement=make())
    best = []

    async def go():
        for _ in range(5 * ITERATIONS):
            await engine.step()
            if engine._state.phase is IterationPhase.EVALUATE_POPULATION and engine.iteration:
                assert engine.population.get_genome_count() == SIZE
                best.append(max(g.evaluation for g in engine.population.population))

    asyncio.run(go())
    assert best == sorted(best)


def test_truncation_keeps_exactly_the_k_best_of_parents_and_offspring():
    random.seed(3)
    engine = _float_engine(replacement=truncation_replacement(SIZE))

    async def go():
        for _ in range(4):
            await engine.step()
        union = [*engine.population.population, *engine.offspring_population.population]
        expected = sorted((g.evaluation for g in union), reverse=True)[:SIZE]
        await engine.step()
        return expected, sorted((g.evaluation for g in engine.population.population), reverse=True)

    expected, actual = asyncio.run(go())
    assert actual == expected


def test_reuse_gives_the_same_result_as_full_evaluation_on_a_deterministic_task():
    results = {}
    for name, policy in (("full", None), ("reuse", ReuseEvaluation())):
        random.seed(4)
        engine = _float_engine(replacement=elitist_replacement(1), policy=policy)
        population = engine.run()
        results[name] = sorted((g.phenotype, g.evaluation) for g in population.population)

    assert results["reuse"] == results["full"]


def _panel_engine(llm, **kwargs):
    random.seed(0)
    return build_haiku_panel_experiment(
        llm,
        panel=haiku_panel(themes=("a", "b")),
        iterations=2,
        population_size=4,
        replacement_policy=truncation_replacement(2),
        **kwargs,
    ).build()


def test_missing_usage_is_reported_as_unknown_not_as_zero():
    engine = _panel_engine(OfflineChatModel(report_usage=False), prices=None)

    engine.run()

    usage = engine.budget_manager.summary()
    assert usage.calls > 0 and usage.usage_complete is False and usage.cost_complete is False


def test_a_parse_failure_marks_the_trial_failed_and_keeps_the_error_type():
    engine = _panel_engine(OfflineChatModel(parse_failures=["HaikuEvaluation"]))

    with pytest.raises(ValueError):
        engine.run()

    failed = [t for t in engine.progress.trials if t.status == "failed"]
    assert failed and failed[0].diagnostics["error_type"] == "ValueError"
    assert any(c.status == "parse_error" for c in engine.progress.calls)


def test_cancellation_leaves_interrupted_trials_and_a_resumable_checkpoint(tmp_path):
    llm = OfflineChatModel(cancel_after=12)
    functions_engine = build_haiku_panel_experiment(
        llm,
        panel=haiku_panel(themes=("a", "b")),
        iterations=2,
        population_size=4,
        checkpoint_dir=tmp_path,
        replacement_policy=truncation_replacement(2),
    ).build()
    random.seed(0)
    with pytest.raises(asyncio.CancelledError):
        functions_engine.run()
    assert any(t.status == "interrupted" for t in functions_engine.progress.trials)
    assert any(c.status == "cancelled" for c in functions_engine.progress.calls)

    healthy = build_haiku_panel_experiment(
        OfflineChatModel(),
        panel=haiku_panel(themes=("a", "b")),
        iterations=2,
        population_size=4,
        checkpoint_dir=tmp_path,
        replacement_policy=truncation_replacement(2),
    ).build()
    population = healthy.from_checkpoint().run()

    assert healthy.iteration == 2 and all(g.has_complete_evaluation for g in population.population)


def test_budget_exhaustion_stops_cleanly_and_keeps_the_last_complete_generation():
    engine = _panel_engine(OfflineChatModel(), budget=ExperimentBudget(max_calls=30))

    population = engine.run()

    assert engine.progress.stop_reason == "max_calls" and len(engine.progress.calls) <= 30
    assert population.get_genome_count() > 0 and all(g.has_complete_evaluation for g in population.population)


@pytest.mark.parametrize("batch_size", [1, 3])
def test_ties_at_the_survivor_boundary_are_kept_and_chosen_in_the_same_order_as_full_evaluation(batch_size):
    from test_bounded_evaluation import Lab, _final

    table = {f"s{n}": {"c0": 50.0, "c1": 50.0} for n in range(6)}
    table["s0"] = {"c0": 90.0, "c1": 90.0}
    table["s5"] = {"c0": 10.0, "c1": 10.0}

    class Tied(Lab):
        def score(self, prompt, case_id):
            return table.get(prompt, {"c0": 50.0, "c1": 50.0})[case_id]

    outcomes = {}
    for name, policy in (("full", ReuseEvaluation()), ("bounded", BoundedEvaluation(batch_size))):
        random.seed(7)
        lab = Tied(cases=2)
        outcomes[name] = (_final(lab.engine(policy, 3)), lab.stages)

    assert outcomes["bounded"][0] == outcomes["full"][0]
    assert outcomes["bounded"][1] <= outcomes["full"][1]


def test_a_tiny_run_can_be_recomputed_by_hand_from_calls_to_dollars():
    llm = FakeChatModel(max_tokens=10)
    prices = PriceBook(
        version="hand-v1",
        effective_date="2026-12-01",
        rates={"fake-model": ModelPrice(input_usd=Decimal("2"), output_usd=Decimal("8"))},
    )
    random.seed(0)
    engine = build_haiku_panel_experiment(
        llm,
        panel=haiku_panel(themes=("a",)),
        iterations=1,
        population_size=2,
        mutation_rate=1.0,
        prices=prices,
        budget=ExperimentBudget(input_bounds={"fake-model": 100}),
        evaluation_policy=ReuseEvaluation(),
        replacement_policy=truncation_replacement(2),
    ).build()

    engine.run()

    # 2 initial evaluations + 2 crossovers + 2 mutations + 2 offspring evaluations,
    # each evaluation being one generation call and one judge call: 4 + 2 + 2 + 4.
    calls = engine.budget_manager.calls
    assert len(calls) == 12 and {c.role for c in calls} == {"generation", "judge", "crossover", "mutation"}
    assert sum((c.tokens_in or 0) + (c.tokens_out or 0) for c in calls) == 12 * (11 + 7)
    per_call = (Decimal("2") * 11 + Decimal("8") * 7) / 1_000_000
    assert engine.budget_manager.summary().cost_usd == 12 * per_call


def test_the_history_view_agrees_with_the_trial_table_and_never_shows_a_skipped_candidate_as_zero(tmp_path):
    config = StudyConfig.model_validate(
        {
            "study_id": "history",
            "task": "haiku",
            "backend": "fake",
            "population_size": 6,
            "iterations": 2,
            "train_cases": 2,
            "seeds": [0],
            "validation_finalists": 1,
            "baseline": False,
            "variants": [
                {
                    "name": "bounded",
                    "policy": "bounded",
                    "replacement": "truncation",
                    "k": 2,
                    "policy_params": {"batch_size": 1},
                }
            ],
        }
    )
    run_study(config, tmp_path)
    run = tmp_path / "history" / "bounded-seed0"
    summary = json.loads((run / "summary.json").read_text())
    with (run / "trials.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    store = SqliteCheckpointer(run / "run.db", "bounded-seed0")

    records = store.list_checkpoints("bounded-seed0")
    details = [store.get_checkpoint(r.id) for r in records]

    assert sum(r.usage.calls for r in records if r.usage) == summary["optimisation_usage"]["total"]["calls"]
    csv_stage_calls = sum(int(r["generation_calls"]) + int(r["judge_calls"]) for r in rows)
    assert csv_stage_calls == sum(
        r.usage.calls for r in records if r.usage and r.phase in {"evaluate_population", "evaluate_offspring"}
    )
    assert sum(r.pruned_count for r in records) == summary["pruned_total"] > 0
    pruned = [g for d in details for g in (d.offspring_population or []) if g.evaluation_status == "pruned"]
    assert pruned and all(g.fitness is None for g in pruned)
    assert {g.id for g in pruned} <= {r["genome_id"] for r in rows}
