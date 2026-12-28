import asyncio
from collections import Counter

import pytest
from experiments.float_genome import FloatGenome

from genai_opt.optimizer_engine import ExperimentBuilder, FullEvaluation, ReuseEvaluation
from genai_opt.optimizer_engine.checkpointer import FilesystemCheckpointer
from genai_opt.optimizer_engine.convergence_criterion.convergence_criterion import (
    iteration_limited_convergence,
)
from genai_opt.optimizer_engine.engine import Engine
from genai_opt.optimizer_engine.engine_state import IterationPhase
from genai_opt.optimizer_engine.experiment_controller import NullExperimentController
from genai_opt.optimizer_engine.mutation_policy.mutation_policy import random_mutation
from genai_opt.optimizer_engine.population import Population
from genai_opt.optimizer_engine.replacement_policy import elitist_replacement
from genai_opt.optimizer_engine.reproduction_policy.parent_selection import (
    tournament_selection,
)
from genai_opt.optimizer_engine.reproduction_policy.reproduction_policy import (
    ReproductionPolicy,
)
from genai_opt.optimizer_engine.reproduction_policy.reproduction_strategy import (
    generational_reproduction,
)


def _build_test_engine(iterations=5, checkpointer=None, reuse_evaluations=False, replacement_policy=None):
    """Helper to build a complete engine with FloatGenome population."""
    target = 50.0
    genomes = [FloatGenome(phenotype=float(v), target=target) for v in range(10, 110, 10)]
    population = Population(genomes)

    convergence_criterion = iteration_limited_convergence(iterations)
    mutation_policy = random_mutation(0.3)
    reproduction_policy = ReproductionPolicy(
        generational_reproduction(10),
        tournament_selection,
    )
    return Engine(
        population=population,
        convergence_criterion=convergence_criterion,
        mutation_policy=mutation_policy,
        reproduction_policy=reproduction_policy,
        checkpointer=checkpointer,
        experiment_controller=NullExperimentController(),
        reuse_evaluations=reuse_evaluations,
        replacement_policy=replacement_policy,
    )


def test_full_engine_run():
    """Build a complete engine manually and verify it runs end-to-end."""
    engine = _build_test_engine(iterations=5)
    result = engine.run()

    assert result.get_genome_count() > 0, "Returned population should have genomes"
    for genome in result.population:
        # Accessing evaluation should not raise ValueError if genome was evaluated
        _ = genome.evaluation


def test_experiment_convergence():
    """Engine should stop after exactly the configured number of iterations."""
    engine = _build_test_engine(iterations=3)
    engine.run()

    assert engine.iteration == 3, f"Expected 3 iterations, got {engine.iteration}"


@pytest.mark.parametrize(
    ("reuse", "policy", "pairs"),
    [
        (False, None, 48),
        (True, None, 32),
        (False, FullEvaluation(), 48),
        (False, ReuseEvaluation(), 32),
        (True, ReuseEvaluation(), 32),
    ],
)
def test_three_generations_report_only_scheduled_operations(reuse, policy, pairs):
    class Recorder(NullExperimentController):
        def __init__(self):
            super().__init__()
            self.phases = []
            self.counts = Counter()

        async def control_iteration(self, iteration_metadata):
            self.phases.append(iteration_metadata.phase)

        async def control_operation(self, iteration, phase, operation):
            self.counts[operation.kind] += 1

    recorder = Recorder()
    # Keep the legacy positional arguments through replacement_policy.
    builder = ExperimentBuilder(
        lambda: Population([FloatGenome(float(i)) for i in range(8)]),
        iteration_limited_convergence(3),
        random_mutation(1.0),
        ReproductionPolicy(generational_reproduction(8), tournament_selection),
        None,
        recorder,
        reuse,
        elitist_replacement(1),
        evaluation_policy=policy,
    )
    result = builder.build().run()
    assert recorder.phases == list(IterationPhase) * 3
    assert recorder.counts == {"invoke": pairs, "evaluate": pairs, "crossover": 24, "mutation": 24}
    assert all(g.has_complete_evaluation for g in result.population)


def test_custom_policy_plans_both_phases_and_legacy_engine_slots_still_work():
    class RecordingPolicy:
        def __init__(self):
            self.batches = []

        def plan(self, genomes):
            self.batches.append(tuple(genomes))
            return genomes

    parents = Population([FloatGenome(10.0), FloatGenome(20.0)])
    policy = RecordingPolicy()
    engine = Engine(
        parents,
        iteration_limited_convergence(1),
        random_mutation(0.0),
        ReproductionPolicy(generational_reproduction(2), tournament_selection),
        None,
        None,
        False,
        None,
        evaluation_policy=policy,
    )
    children = engine.run()
    assert policy.batches == [tuple(parents.population), tuple(children.population)]


def test_legacy_flag_and_policy_remain_in_sync_when_reconfigured():
    engine = _build_test_engine()
    engine.reuse_evaluations = True
    assert isinstance(engine.evaluation_policy, ReuseEvaluation)
    engine.evaluation_policy = FullEvaluation()
    assert not engine.reuse_evaluations


@pytest.mark.parametrize("constructor", [Engine, ExperimentBuilder])
def test_reuse_flag_rejects_conflicting_policy_before_running(constructor):
    with pytest.raises(ValueError, match="reuse_evaluations=True"):
        constructor(
            Population() if constructor is Engine else Population,
            iteration_limited_convergence(1),
            random_mutation(0.0),
            ReproductionPolicy(generational_reproduction(2), tournament_selection),
            reuse_evaluations=True,
            evaluation_policy=FullEvaluation(),
        )


def test_engine_reuses_offspring_evaluations_at_next_iteration():
    """With reuse enabled, evaluated children are not invoked a second time."""
    engine = _build_test_engine(iterations=2, reuse_evaluations=True)

    async def run_first_iteration() -> tuple[list[float], list[float]]:
        # Evaluate initial population, reproduce and mutate children, then score them.
        await engine.step()
        await engine.step()
        await engine.step()
        await engine.step()
        offspring_invocations = [genome.invocation for genome in engine.offspring_population.population]
        offspring_fitnesses = [genome.evaluation for genome in engine.offspring_population.population]
        await engine.step()  # Replace the current population with those scored children.
        return offspring_invocations, offspring_fitnesses

    invocations, fitnesses = asyncio.run(run_first_iteration())
    operations = asyncio.run(engine.step())

    assert engine._state.phase is IterationPhase.REPRODUCE
    assert operations.operations == []
    assert [genome.invocation for genome in engine.population.population] == invocations
    assert [genome.evaluation for genome in engine.population.population] == fitnesses


def test_elitist_replacement_preserves_best_fitness_across_generations():
    engine = _build_test_engine(
        iterations=4,
        reuse_evaluations=True,
        replacement_policy=elitist_replacement(elite_count=1),
    )

    async def record_best_fitness_per_generation() -> list[float]:
        best_scores = []
        for _ in range(4):
            await engine.step()  # evaluate current population
            await engine.step()  # reproduce
            await engine.step()  # mutate
            await engine.step()  # evaluate offspring
            await engine.step()  # elitist replacement
            best_scores.append(max(genome.evaluation for genome in engine.population.population))
        return best_scores

    best_scores = asyncio.run(record_best_fitness_per_generation())

    assert best_scores == sorted(best_scores)


def test_engine_resumes_from_a_phase_checkpoint(tmp_path):
    """A resumed engine continues at the saved phase without redoing it."""
    checkpointer = FilesystemCheckpointer(tmp_path)
    engine = _build_test_engine(iterations=3, checkpointer=checkpointer)

    asyncio.run(engine.step())
    asyncio.run(engine.step())
    assert engine._state.phase is IterationPhase.MUTATE

    resumed_engine = _build_test_engine(iterations=3, checkpointer=checkpointer).from_checkpoint()
    assert resumed_engine._state.phase is IterationPhase.MUTATE

    result = resumed_engine.run()
    assert resumed_engine.iteration == 3
    assert result.get_genome_count() == 10
