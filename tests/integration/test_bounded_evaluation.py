"""Bounded evaluation: same survivors as full evaluation, fewer stages.

Scores come from a frozen matrix (a deterministic function of prompt and case),
so a full and a bounded run see the very same numbers and can be compared
exactly. No language model is called.
"""

import asyncio
import hashlib
import random

import pytest
from experiments.case_panel import Case, CasePanel, PanelPromptGenome
from experiments.float_genome import FloatGenome

from fakes import FakeChatModel
from genai_opt.adapters.simple_system_prompt_genome import SimpleSystemPromptPhenotype
from genai_opt.optimizer_engine import BoundedEvaluation, FullEvaluation, Population, ReuseEvaluation
from genai_opt.optimizer_engine.checkpointer import FilesystemCheckpointer
from genai_opt.optimizer_engine.convergence_criterion.convergence_criterion import iteration_limited_convergence
from genai_opt.optimizer_engine.engine import Engine
from genai_opt.optimizer_engine.engine_state import IterationPhase
from genai_opt.optimizer_engine.experiment_controller import NullExperimentController
from genai_opt.optimizer_engine.history import EvaluationStatus
from genai_opt.optimizer_engine.mutation_policy.mutation_policy import random_mutation
from genai_opt.optimizer_engine.replacement_policy import elitist_replacement, truncation_replacement
from genai_opt.optimizer_engine.reproduction_policy.parent_selection import tournament_selection
from genai_opt.optimizer_engine.reproduction_policy.reproduction_policy import ReproductionPolicy
from genai_opt.optimizer_engine.reproduction_policy.reproduction_strategy import generational_reproduction

LLM = FakeChatModel()


def _name(*parts: str) -> str:
    return hashlib.md5("/".join(parts).encode()).hexdigest()[:8]


class Lab:
    """A panel experiment over a frozen score matrix, counting every stage that runs."""

    def __init__(self, scores=None, cases=4, repeats=1, seed=0):
        self.seed = seed
        self.scores = scores
        self.stages = 0
        self.panel = CasePanel(
            name="lab",
            split="train",
            cases=tuple(Case(case_id=f"c{n}", text=f"t{n}", group=f"g{n}") for n in range(cases)),
            repeats=repeats,
        )

    def score(self, prompt, case_id):
        if self.scores is not None:
            return self.scores[prompt][case_id]
        return random.Random(f"{self.seed}|{prompt}|{case_id}").uniform(0, 100)

    @property
    def functions(self):
        async def invoke(phenotype, case):
            return phenotype.system_prompt

        async def evaluate(prompt, case):
            self.stages += 1
            return self.score(prompt, case.case_id)

        def mutate(phenotype):
            return SimpleSystemPromptPhenotype(system_prompt=_name(phenotype.system_prompt, "m"), llm=LLM)

        def crossover(a, b):
            return SimpleSystemPromptPhenotype(system_prompt=_name(a.system_prompt, b.system_prompt), llm=LLM)

        return {
            "panel": self.panel,
            "case_invoke_function": invoke,
            "case_evaluate_function": evaluate,
            "mutate_function": mutate,
            "crossover_function": crossover,
        }

    def genome(self, prompt):
        return PanelPromptGenome(SimpleSystemPromptPhenotype(system_prompt=prompt, llm=LLM), **self.functions)

    def engine(self, policy, k, size=6, iterations=3, checkpointer=None, replacement=None):
        return Engine(
            population=Population([self.genome(f"seed{n}") for n in range(size)]),
            convergence_criterion=iteration_limited_convergence(iterations),
            mutation_policy=random_mutation(0.5),
            reproduction_policy=ReproductionPolicy(generational_reproduction(size), tournament_selection),
            checkpointer=checkpointer,
            experiment_controller=NullExperimentController(),
            evaluation_policy=policy,
            replacement_policy=replacement or truncation_replacement(k),
        )


def _incumbent(fitness):
    genome = FloatGenome(float(fitness), target=100.0)
    asyncio.run(Population([genome]).evaluate_population())
    assert genome.evaluation == pytest.approx(fitness)
    return genome


async def _drain(population, policy, incumbents, survivors, phase="evaluate_offspring"):
    return [
        op
        async for op in population.evaluate_population_stream(
            evaluation_policy=policy, phase=phase, incumbents=incumbents, survivors=survivors
        )
    ]


def _offspring_round(lab, prompt, incumbents, k):
    candidate = lab.genome(prompt)
    asyncio.run(_drain(Population([candidate]), BoundedEvaluation(batch_size=1), incumbents, k))
    return candidate


@pytest.mark.parametrize("threshold, pruned", [(75, True), (61, True), (60, False), (50, False)])
def test_candidate_with_upper_bound_60_is_pruned_only_when_strictly_below_the_threshold(threshold, pruned):
    lab = Lab(scores={"p": {"c0": 20.0, "c1": 99.0}}, cases=2)

    candidate = _offspring_round(lab, "p", [_incumbent(threshold)], k=1)

    assert candidate.is_pruned is pruned
    if pruned:
        assert lab.stages == 1
        assert candidate.evaluation_status is EvaluationStatus.PRUNED
        assert candidate.pruned.upper_bound == pytest.approx(60.0)
        assert candidate.pruned.threshold == threshold
        assert candidate.pruned.skipped_stages == 1
        with pytest.raises(ValueError, match="pruned"):
            _ = candidate.evaluation
    else:
        assert lab.stages == 2
        assert candidate.evaluation_status is EvaluationStatus.COMPLETE
        assert candidate.evaluation == pytest.approx(59.5)


def test_nothing_is_pruned_when_all_scores_are_zero():
    lab = Lab(scores={"p": {"c0": 0.0, "c1": 0.0}}, cases=2)

    candidate = _offspring_round(lab, "p", [_incumbent(0.0)], k=1)

    assert not candidate.is_pruned and candidate.evaluation == 0.0


def test_no_pruning_without_enough_complete_incumbents():
    lab = Lab(scores={"p": {"c0": 0.0, "c1": 0.0}}, cases=2)

    candidate = _offspring_round(lab, "p", [_incumbent(90.0)], k=2)

    assert candidate.has_complete_evaluation


def test_the_initial_population_is_never_pruned():
    lab = Lab(scores={"p": {"c0": 0.0, "c1": 0.0}}, cases=2)
    candidate = lab.genome("p")

    asyncio.run(
        _drain(Population([candidate]), BoundedEvaluation(1), [_incumbent(99.0)], 1, phase="evaluate_population")
    )

    assert candidate.has_complete_evaluation and lab.stages == 2


def test_a_genome_without_a_declared_range_is_never_pruned():
    class Unbounded(PanelPromptGenome):
        fitness_range = None

    lab = Lab(scores={"p": {"c0": 0.0, "c1": 0.0}}, cases=2)
    candidate = Unbounded(SimpleSystemPromptPhenotype(system_prompt="p", llm=LLM), **lab.functions)

    asyncio.run(_drain(Population([candidate]), BoundedEvaluation(1), [_incumbent(99.0)], 1))

    assert candidate.has_complete_evaluation


def test_a_score_outside_the_declared_range_is_rejected():
    lab = Lab(scores={"p": {"c0": 101.0, "c1": 0.0}}, cases=2)

    with pytest.raises(ValueError, match="outside the declared fitness_range"):
        asyncio.run(Population([lab.genome("p")]).evaluate_population())


def test_full_evaluation_of_a_panel_genome_runs_every_case_and_repeat():
    lab = Lab(scores={"p": {"c0": 10.0, "c1": 30.0}}, cases=2, repeats=3)
    genome = lab.genome("p")

    asyncio.run(Population([genome]).evaluate_population(evaluation_policy=FullEvaluation()))

    assert lab.stages == 6 and genome.evaluation == pytest.approx(20.0)


def test_a_pruned_genome_survives_serialization_and_stays_without_fitness():
    lab = Lab(scores={"p": {"c0": 20.0, "c1": 99.0}}, cases=2)
    candidate = _offspring_round(lab, "p", [_incumbent(75.0)], k=1)

    restored = PanelPromptGenome.from_json(candidate.to_json(), llm=LLM, **lab.functions)

    assert restored.is_pruned and restored.pruned == candidate.pruned
    assert restored.is_resolved and not restored.has_complete_evaluation


def test_a_stale_pruned_flag_is_cleared_when_the_genome_is_evaluated_again():
    lab = Lab(scores={"p": {"c0": 20.0, "c1": 99.0}}, cases=2)
    candidate = _offspring_round(lab, "p", [_incumbent(75.0)], k=1)

    asyncio.run(Population([candidate]).evaluate_population(evaluation_policy=FullEvaluation()))

    assert not candidate.is_pruned and candidate.evaluation == pytest.approx(59.5)


def _final(engine):
    population = engine.run()
    return sorted((g.phenotype.system_prompt, g.evaluation) for g in population.population)


@pytest.mark.parametrize("k", [1, 2, 3, 6])
@pytest.mark.parametrize("seed", range(6))
def test_bounded_and_full_evaluation_select_the_same_survivors(seed, k):
    random.seed(seed)
    full_lab = Lab(seed=seed, cases=5)
    full = _final(full_lab.engine(FullEvaluation(), k))

    random.seed(seed)
    bounded_lab = Lab(seed=seed, cases=5)
    bounded = _final(bounded_lab.engine(BoundedEvaluation(batch_size=2), k))

    assert bounded == full
    assert bounded_lab.stages <= full_lab.stages


def test_bounded_evaluation_saves_stages_beyond_what_reuse_saves():
    reuse_total = bounded_total = 0
    for seed in range(8):
        random.seed(seed)
        reuse_lab = Lab(seed=seed, cases=3)
        reuse = _final(reuse_lab.engine(ReuseEvaluation(), 2, size=8))
        random.seed(seed)
        bounded_lab = Lab(seed=seed, cases=3)
        bounded = _final(bounded_lab.engine(BoundedEvaluation(batch_size=2), 2, size=8))
        assert bounded == reuse
        reuse_total += reuse_lab.stages
        bounded_total += bounded_lab.stages

    assert bounded_total < reuse_total


class _Flat(Lab):
    def score(self, prompt, case_id):
        return 50.0


def test_all_equal_scores_prune_nothing_and_match_reuse():
    random.seed(3)
    full_lab = _Flat(cases=3)
    full = _final(full_lab.engine(ReuseEvaluation(), 3))
    random.seed(3)
    bounded_lab = _Flat(cases=3)
    bounded = _final(bounded_lab.engine(BoundedEvaluation(batch_size=1), 3))

    assert bounded == full and bounded_lab.stages == full_lab.stages


def test_other_replacement_policies_get_full_evaluation_of_everything():
    random.seed(1)
    lab = Lab(seed=1, cases=3)
    engine = lab.engine(BoundedEvaluation(batch_size=1), 1, replacement=elitist_replacement(1))

    engine.run()

    assert lab.stages == 3 * 6 * 4 and not any(g.is_pruned for g in engine.population.population)


def test_pruned_offspring_are_reported_and_the_run_resumes_before_replacement(tmp_path):
    random.seed(4)
    lab = Lab(seed=4, cases=2)
    engine = lab.engine(
        BoundedEvaluation(batch_size=1),
        1,
        size=8,
        checkpointer=FilesystemCheckpointer(tmp_path, restore_context={**lab.functions, "llm": LLM}),
        iterations=2,
    )

    async def to_replace():
        metadata = None
        for _ in range(4):
            metadata = await engine.step()
        return metadata

    metadata = asyncio.run(to_replace())
    assert engine._state.phase is IterationPhase.REPLACE
    pruned = [g for g in engine.offspring_population.population if g.is_pruned]
    assert pruned and metadata.pruned_count == len(pruned) and metadata.skipped_stages > 0

    stages_before = lab.stages
    resumed_lab = Lab(seed=4, cases=2)
    resumed = resumed_lab.engine(
        BoundedEvaluation(batch_size=1),
        1,
        size=8,
        checkpointer=FilesystemCheckpointer(tmp_path, restore_context={**resumed_lab.functions, "llm": LLM}),
        iterations=2,
    ).from_checkpoint()
    assert len([g for g in resumed.offspring_population.population if g.is_pruned]) == len(pruned)
    stages_at_restore = resumed_lab.stages

    population = resumed.run()

    assert all(g.has_complete_evaluation for g in population.population)
    assert resumed.iteration == 2
    assert stages_before == lab.stages and stages_at_restore == 0


def test_truncation_replacement_ignores_pruned_genomes_and_never_invents_a_fitness():
    lab = Lab(
        scores={"a": {"c0": 90.0, "c1": 90.0}, "b": {"c0": 10.0, "c1": 10.0}, "p": {"c0": 0.0, "c1": 0.0}}, cases=2
    )
    parents, offspring = Population([lab.genome("a")]), Population([lab.genome("b"), lab.genome("p")])
    asyncio.run(parents.evaluate_population())
    asyncio.run(_drain(offspring, BoundedEvaluation(1), parents.population, 1))

    assert [g.is_pruned for g in offspring.population] == [True, True]
    survivors = truncation_replacement(1)(parents, offspring)

    assert [g.phenotype.system_prompt for g in survivors.population] == ["a"]


def test_truncation_replacement_fails_when_pruning_left_too_few_candidates():
    lab = Lab(scores={"a": {"c0": 90.0, "c1": 90.0}, "p": {"c0": 0.0, "c1": 0.0}}, cases=2)
    parents, offspring = Population([lab.genome("a")]), Population([lab.genome("p")])
    asyncio.run(parents.evaluate_population())
    asyncio.run(_drain(offspring, BoundedEvaluation(1), parents.population, 1))

    with pytest.raises(ValueError, match="not contain enough"):
        truncation_replacement(2)(parents, offspring)


def test_policy_settings_are_validated_and_must_match_on_resume():
    with pytest.raises(ValueError, match="batch_size"):
        BoundedEvaluation(batch_size=0)
    policy = BoundedEvaluation(batch_size=3)
    policy.load_state_dict(policy.state_dict())
    with pytest.raises(ValueError, match="batch_size"):
        BoundedEvaluation(batch_size=2).load_state_dict(policy.state_dict())


@pytest.mark.parametrize("threshold, pruned", [(75, True), (60.5, True), (60, False)])
def test_five_cases_with_two_zeros_have_upper_bound_60(threshold, pruned):
    scores = {"p": {"c0": 0.0, "c1": 0.0, "c2": 100.0, "c3": 100.0, "c4": 100.0}}
    lab = Lab(scores=scores, cases=5)

    candidate = _offspring_round(lab, "p", [_incumbent(threshold)], k=1)

    assert candidate.is_pruned is pruned
    assert lab.stages == (2 if pruned else 5)
    if pruned:
        assert candidate.pruned.upper_bound == pytest.approx(60.0)
