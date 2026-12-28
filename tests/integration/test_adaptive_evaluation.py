"""Adaptive evaluation: extra samples go to the candidates the survivor choice depends on.

Scores are a frozen function of (prompt, case, sample index), so runs with and
without a resume see the same answers.
"""

import asyncio
import hashlib
import random

import pytest
from experiments.case_panel import Case, CasePanel, PanelPromptGenome, sample_index

from fakes import FakeChatModel
from genai_opt.adapters.simple_system_prompt_genome import SimpleSystemPromptPhenotype
from genai_opt.optimizer_engine import AdaptiveEvaluation, Population, ReuseEvaluation
from genai_opt.optimizer_engine.checkpointer import FilesystemCheckpointer
from genai_opt.optimizer_engine.convergence_criterion.convergence_criterion import iteration_limited_convergence
from genai_opt.optimizer_engine.engine import Engine
from genai_opt.optimizer_engine.engine_state import IterationPhase
from genai_opt.optimizer_engine.experiment_controller import NullExperimentController
from genai_opt.optimizer_engine.mutation_policy.mutation_policy import random_mutation
from genai_opt.optimizer_engine.replacement_policy import truncation_replacement
from genai_opt.optimizer_engine.reproduction_policy.parent_selection import tournament_selection
from genai_opt.optimizer_engine.reproduction_policy.reproduction_policy import ReproductionPolicy
from genai_opt.optimizer_engine.reproduction_policy.reproduction_strategy import generational_reproduction

LLM = FakeChatModel()


class Noisy:
    """Candidates with a true quality, observed with sample-indexed noise."""

    def __init__(self, truth=None, sd=0.0, cases=2, overrides=None, seed=0):
        self.truth, self.sd, self.overrides, self.seed = truth or {}, sd, overrides or {}, seed
        self.panel = CasePanel(
            name="noisy",
            split="train",
            cases=tuple(Case(case_id=f"c{n}", text=f"t{n}", group=f"g{n}") for n in range(cases)),
        )
        self.taken: list[tuple[str, str, int]] = []

    def score(self, prompt, case_id, index):
        if (prompt, case_id, index) in self.overrides:
            return self.overrides[(prompt, case_id, index)]
        base = self.truth.get(prompt)
        if base is None:
            base = random.Random(f"{self.seed}|{prompt}").uniform(20, 80)
        noise = random.Random(f"{self.seed}|{prompt}|{case_id}|{index}").gauss(0, self.sd)
        return min(100.0, max(0.0, base + noise))

    @property
    def functions(self):
        async def invoke(phenotype, case):
            return phenotype.system_prompt

        async def evaluate(prompt, case):
            index = sample_index.get()
            self.taken.append((prompt, case.case_id, index))
            return self.score(prompt, case.case_id, index)

        def mutate(phenotype):
            name = hashlib.md5(f"{phenotype.system_prompt}/m".encode()).hexdigest()[:6]
            return SimpleSystemPromptPhenotype(system_prompt=name, llm=LLM)

        def crossover(a, b):
            name = hashlib.md5(f"{a.system_prompt}&{b.system_prompt}".encode()).hexdigest()[:6]
            return SimpleSystemPromptPhenotype(system_prompt=name, llm=LLM)

        return {
            "panel": self.panel,
            "case_invoke_function": invoke,
            "case_evaluate_function": evaluate,
            "mutate_function": mutate,
            "crossover_function": crossover,
        }

    def genome(self, prompt):
        return PanelPromptGenome(SimpleSystemPromptPhenotype(system_prompt=prompt, llm=LLM), **self.functions)

    def engine(self, policy, k, prompts, size=None, iterations=2, checkpointer=None):
        size = size or len(prompts)
        return Engine(
            population=Population([self.genome(p) for p in prompts]),
            convergence_criterion=iteration_limited_convergence(iterations),
            mutation_policy=random_mutation(0.5),
            reproduction_policy=ReproductionPolicy(generational_reproduction(size), tournament_selection),
            checkpointer=checkpointer,
            experiment_controller=NullExperimentController(),
            evaluation_policy=policy,
            replacement_policy=truncation_replacement(k),
        )


async def _compare(world, policy, incumbents, offspring, k):
    await Population(incumbents).evaluate_population(evaluation_policy=ReuseEvaluation())
    population = Population(offspring)
    stream = population.evaluate_population_stream(
        evaluation_policy=policy, phase="evaluate_offspring", incumbents=incumbents, survivors=k
    )
    return [op async for op in stream]


def _samples(genome):
    return {c: len(v) for c, v in genome.sample_scores().items()}


def test_a_stable_leader_is_confirmed_once_and_nobody_else_is_sampled():
    world = Noisy(truth={"lead": 90.0, "a": 30.0, "b": 30.0})
    lead, a, b = world.genome("lead"), world.genome("a"), world.genome("b")

    policy = AdaptiveEvaluation(max_samples=3)
    asyncio.run(_compare(world, policy, [lead], [a, b], k=1))

    assert _samples(lead) == {"c0": 2, "c1": 2}
    assert _samples(a) == _samples(b) == {"c0": 1, "c1": 1}
    assert {d.reason for d in policy.decisions} == {"leader"}


def test_a_single_inflated_score_is_corrected_by_the_leader_check():
    overrides = {("fluke", "c0", 0): 100.0, ("fluke", "c1", 0): 60.0}
    world = Noisy(truth={"fluke": 40.0, "solid": 70.0}, overrides=overrides)
    solid, fluke = world.genome("solid"), world.genome("fluke")

    asyncio.run(_compare(world, AdaptiveEvaluation(max_samples=3), [solid], [fluke], k=1))

    assert solid.evaluation == pytest.approx(70.0)
    assert fluke.evaluation < solid.evaluation


def test_the_reuse_control_keeps_the_inflated_score_and_picks_the_wrong_candidate():
    overrides = {("fluke", "c0", 0): 100.0, ("fluke", "c1", 0): 60.0}
    world = Noisy(truth={"fluke": 40.0, "solid": 70.0}, overrides=overrides)
    solid, fluke = world.genome("solid"), world.genome("fluke")

    asyncio.run(_compare(world, ReuseEvaluation(), [solid], [fluke], k=1))

    assert fluke.evaluation > solid.evaluation


def test_two_similar_noisy_candidates_are_sampled_in_pairs_but_never_beyond_the_limit():
    world = Noisy(truth={"x": 60.0, "y": 61.0}, sd=15.0)
    x, y = world.genome("x"), world.genome("y")

    policy = AdaptiveEvaluation(max_samples=3, max_rounds=20)
    asyncio.run(_compare(world, policy, [x], [y], k=1))

    assert max(max(_samples(g).values()) for g in (x, y)) == 3
    for decision in policy.decisions:
        assert decision.samples < 3
    by_round: dict[int, set[str]] = {}
    for d in policy.decisions:
        by_round.setdefault(d.round, set()).add(d.case_id)
    assert all(len(cases) == 1 for cases in by_round.values())


def test_a_tie_is_sampled_until_the_limits_and_terminates():
    world = Noisy(truth={"x": 50.0, "y": 50.0})
    x, y = world.genome("x"), world.genome("y")

    asyncio.run(_compare(world, AdaptiveEvaluation(max_samples=2), [x], [y], k=1))

    assert _samples(x) == _samples(y) == {"c0": 2, "c1": 2}


def test_no_extra_samples_without_budget_for_them():
    world = Noisy(truth={"x": 50.0, "y": 50.0})
    x, y = world.genome("x"), world.genome("y")

    policy = AdaptiveEvaluation(max_extra_samples=0)
    asyncio.run(_compare(world, policy, [x], [y], k=1))
    assert policy.decisions == [] and _samples(y) == {"c0": 1, "c1": 1}

    capped = AdaptiveEvaluation(max_extra_samples=3, max_samples=3, max_rounds=20)
    p, q = world.genome("p"), world.genome("q")
    asyncio.run(_compare(world, capped, [p], [q], k=1))
    assert len(capped.decisions) == 3


def test_samples_per_case_may_be_unequal_and_cases_keep_equal_weight():
    world = Noisy(overrides={("g", "c0", 0): 0.0, ("g", "c0", 1): 100.0, ("g", "c0", 2): 50.0, ("g", "c1", 0): 80.0})
    genome = world.genome("g")
    asyncio.run(Population([genome]).evaluate_population())
    for _ in range(2):
        genome.request_sample("c0", "test")
        asyncio.run(genome._advance(_ignore))

    assert _samples(genome) == {"c0": 3, "c1": 1}
    assert genome.evaluation == pytest.approx((50.0 + 80.0) / 2)


async def _ignore(_operation):
    return None


def test_every_extra_sample_is_explained_in_the_log():
    world = Noisy(truth={"x": 60.0, "y": 61.0}, sd=10.0)
    x, y = world.genome("x"), world.genome("y")
    policy = AdaptiveEvaluation(max_samples=3)

    asyncio.run(_compare(world, policy, [x], [y], k=1))

    logged = [r for g in (x, y) for r in g.invocation.results if r.diagnostics.get("extra_sample")]
    assert len(logged) == len(policy.decisions) > 0
    assert all(r.diagnostics["reason"].split(":")[0] in {"leader", "contested"} for r in logged)
    assert not any(r.diagnostics.get("extra_sample") for r in x.invocation.results[:2])


def test_no_candidate_ever_exceeds_the_per_case_limit_in_a_whole_run():
    world = Noisy(sd=12.0, seed=5)
    random.seed(5)
    engine = world.engine(AdaptiveEvaluation(max_samples=3, max_rounds=6), 3, [f"s{n}" for n in range(6)], iterations=3)

    population = engine.run()

    assert all(max(_samples(g).values()) <= 3 for g in population.population)
    assert all(t.status == "complete" for t in engine.progress.trials)
    extra = [t for t in engine.progress.trials if t.diagnostics.get("extra_sample")]
    assert extra and all("reason" in t.diagnostics for t in extra)


@pytest.mark.parametrize("seed", range(3))
def test_a_resumed_run_equals_an_uninterrupted_one_on_the_same_answers(tmp_path, seed):
    prompts = [f"s{n}" for n in range(6)]

    def build(checkpointer=None):
        world = Noisy(sd=12.0, seed=seed)
        return world, world.engine(
            AdaptiveEvaluation(max_samples=3), 3, prompts, iterations=2, checkpointer=checkpointer
        )

    random.seed(seed)
    _, straight = build()
    expected = sorted((g.phenotype.system_prompt, round(g.evaluation, 9)) for g in straight.run().population)

    random.seed(seed)
    _, first = build(
        FilesystemCheckpointer(tmp_path, restore_context={**Noisy(sd=12.0, seed=seed).functions, "llm": LLM})
    )

    async def to_replace():
        for _ in range(4):
            await first.step()

    asyncio.run(to_replace())
    assert first._state.phase is IterationPhase.REPLACE
    world2 = Noisy(sd=12.0, seed=seed)
    resumed = world2.engine(
        AdaptiveEvaluation(max_samples=3),
        3,
        prompts,
        iterations=2,
        checkpointer=FilesystemCheckpointer(tmp_path, restore_context={**world2.functions, "llm": LLM}),
    ).from_checkpoint()

    actual = sorted((g.phenotype.system_prompt, round(g.evaluation, 9)) for g in resumed.run().population)

    assert actual == expected


def test_settings_are_validated_and_must_match_on_resume():
    with pytest.raises(ValueError):
        AdaptiveEvaluation(max_samples=1, leader_min_samples=2)
    with pytest.raises(ValueError):
        AdaptiveEvaluation(window=-1)
    policy = AdaptiveEvaluation()
    policy.load_state_dict(policy.state_dict())
    with pytest.raises(ValueError, match="Incompatible"):
        AdaptiveEvaluation(window=1.0).load_state_dict(policy.state_dict())


def test_a_genome_without_cases_is_treated_like_reuse():
    from experiments.float_genome import FloatGenome

    a, b = FloatGenome(10.0), FloatGenome(20.0)
    asyncio.run(Population([a]).evaluate_population())
    policy = AdaptiveEvaluation()

    ops = asyncio.run(_compare(None, policy, [a], [b], k=1))

    assert len(ops) == 2 and policy.decisions == []


def test_adaptive_sampling_stops_at_the_call_budget_and_never_exceeds_it():
    from experiments.haiku_experiment import build_haiku_panel_experiment, haiku_panel

    from genai_opt.optimizer_engine import ExperimentBudget

    llm = FakeChatModel()
    engine = build_haiku_panel_experiment(
        llm,
        panel=haiku_panel(themes=("hanami", "tsukimi")),
        iterations=3,
        population_size=4,
        budget=ExperimentBudget(max_calls=60),
        evaluation_policy=AdaptiveEvaluation(max_samples=3),
        replacement_policy=truncation_replacement(2),
    ).build()

    engine.run()

    assert engine.progress.stop_reason == "max_calls"
    assert len(engine.progress.calls) <= 60
    assert max(max(g.sample_counts().values()) for g in engine.population.population) <= 3
