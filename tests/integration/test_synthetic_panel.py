"""Transactions as D (local, 0-70) plus J (judge, 0-30), and bounded evaluation on them."""

import asyncio

import pytest
from experiments.case_panel import Case, CasePanel, PanelPromptGenome, assert_disjoint_groups
from experiments.float_genome import FloatGenome
from experiments.haiku_experiment import THEME_SPLITS, haiku_panel
from experiments.synthetic_data_experiment import (
    FITNESS_RANGE,
    JUDGE_SCORE_MAX,
    LOCAL_SCORE_MAX,
    build_synthetic_panel_experiment,
    evaluate_synthetic_batch_function,
    judge_synthetic_batch_function,
    local_synthetic_score,
    synthetic_panel,
    synthetic_panel_functions,
)

from fakes import INVALID_SYNTHETIC_BATCH, MEDIOCRE_SYNTHETIC_BATCH, VALID_SYNTHETIC_BATCH, FakeChatModel
from genai_opt.adapters.simple_system_prompt_genome import SimpleSystemPromptPhenotype
from genai_opt.optimizer_engine import BoundedEvaluation, Population
from genai_opt.optimizer_engine.replacement_policy import truncation_replacement

BATCHES = {"good": VALID_SYNTHETIC_BATCH, "weak": MEDIOCRE_SYNTHETIC_BATCH, "broken": INVALID_SYNTHETIC_BATCH}
JUDGE_PART = 30.0 * (0.5 * 85 + 0.5 * 80) / 100.0


def test_the_local_part_is_the_sum_of_its_three_components_and_stays_in_range():
    for batch in BATCHES.values():
        local = local_synthetic_score(batch)
        parts = [local.diagnostics.get(k, 0.0) for k in ("constraint_score", "diversity_score", "distribution_score")]
        assert local.score == pytest.approx(sum(parts))
        assert 0.0 <= local.score <= LOCAL_SCORE_MAX
    assert LOCAL_SCORE_MAX + JUDGE_SCORE_MAX == FITNESS_RANGE[1]


def test_a_good_batch_may_still_gain_up_to_30_points_from_the_judge():
    local = local_synthetic_score(VALID_SYNTHETIC_BATCH)

    assert local.score == pytest.approx(69.93, abs=0.01)
    assert local.bounds == pytest.approx((69.93, 99.93), abs=0.01)
    assert not local.skip_judge and local.diagnostics["judged"] is True


@pytest.mark.parametrize("name, score", [("weak", 33.125), ("broken", 0.0)])
def test_weak_and_broken_batches_are_settled_locally_with_no_judge(name, score):
    local = local_synthetic_score(BATCHES[name])

    assert local.skip_judge and local.score == pytest.approx(score)
    assert local.bounds == (local.score, local.score)


def test_the_total_fitness_is_the_exported_local_plus_judge_components():
    llm = FakeChatModel()
    result = asyncio.run(evaluate_synthetic_batch_function(llm)(VALID_SYNTHETIC_BATCH))

    assert result.value == pytest.approx(result.diagnostics["local_score"] + JUDGE_PART)
    assert result.diagnostics["judge_score"] == pytest.approx(JUDGE_PART)
    assert result.diagnostics["domain_realism"] == 85 and result.diagnostics["anomaly_plausibility"] == 80
    assert result.diagnostics["constraint_score"] + result.diagnostics["diversity_score"] + result.diagnostics[
        "distribution_score"
    ] == pytest.approx(result.diagnostics["local_score"])


def test_the_judge_is_not_asked_about_a_batch_that_is_settled_locally():
    llm = FakeChatModel()
    result = asyncio.run(evaluate_synthetic_batch_function(llm)(MEDIOCRE_SYNTHETIC_BATCH))

    assert result.value == pytest.approx(33.125) and result.diagnostics["judge_score"] == 0.0
    assert llm.requested_schemas == []


def _lab(cases=2):
    llm = FakeChatModel()
    panel = CasePanel(
        name="syn",
        split="train",
        cases=tuple(Case(case_id=f"c{n}", text=f"s{n}", group=f"g{n}") for n in range(cases)),
    )
    functions = synthetic_panel_functions(llm, panel)
    judged = []

    async def invoke(phenotype, case):
        return BATCHES[phenotype.system_prompt]

    base_judge = judge_synthetic_batch_function(llm)

    async def judge(batch, case, local):
        judged.append(case.case_id)
        return await base_judge(batch, case, local)

    functions.update(case_invoke_function=invoke, case_judge_function=judge)

    def genome(kind):
        return PanelPromptGenome(SimpleSystemPromptPhenotype(system_prompt=kind, llm=llm), **functions)

    return genome, judged, llm


async def _offspring(candidate, incumbent_fitness, k=1):
    incumbent = FloatGenome(incumbent_fitness, target=100.0)
    await Population([incumbent]).evaluate_population()
    stream = Population([candidate]).evaluate_population_stream(
        evaluation_policy=BoundedEvaluation(1), phase="evaluate_offspring", incumbents=[incumbent], survivors=k
    )
    return [op async for op in stream]


def test_a_batch_with_upper_bound_99_93_is_pruned_before_the_judge_when_the_threshold_is_higher():
    genome, judged, _ = _lab(cases=1)
    candidate = genome("good")

    asyncio.run(_offspring(candidate, 99.95))

    assert candidate.is_pruned and judged == []
    assert candidate.pruned.upper_bound == pytest.approx(99.93, abs=0.01)
    assert candidate.pruned.threshold == pytest.approx(99.95)


def test_the_same_batch_is_judged_and_completed_when_the_threshold_is_lower():
    genome, judged, _ = _lab(cases=1)
    candidate = genome("good")

    asyncio.run(_offspring(candidate, 99.9))

    assert not candidate.is_pruned and judged == ["c0"]
    assert candidate.evaluation == pytest.approx(69.93434873949579 + JUDGE_PART)


def test_a_weak_first_case_lets_us_skip_the_second_generation_and_its_judge():
    genome, judged, _ = _lab(cases=2)
    candidate = genome("weak")

    asyncio.run(_offspring(candidate, 75.0))

    assert candidate.is_pruned and judged == []
    assert candidate.pruned.upper_bound == pytest.approx((33.125 + 100.0) / 2)
    assert candidate.pruned.skipped_stages == 2


def test_with_a_lower_threshold_the_weak_candidate_is_completed_without_ever_calling_the_judge():
    genome, judged, _ = _lab(cases=2)
    candidate = genome("weak")

    asyncio.run(_offspring(candidate, 60.0))

    assert candidate.evaluation == pytest.approx(33.125) and judged == []


def test_an_out_of_range_local_score_is_rejected():
    genome, _, llm = _lab(cases=1)
    candidate = genome("good")
    candidate._case_evaluate_function = None

    async def too_big(batch, case):
        from experiments.case_panel import LocalScore

        from genai_opt.optimizer_engine.utils.timed_operation import AdapterResult

        return AdapterResult(LocalScore(95.0, 30.0))

    broken = PanelPromptGenome(
        SimpleSystemPromptPhenotype(system_prompt="good", llm=llm),
        panel=candidate.panel,
        case_invoke_function=candidate._case_invoke_function,
        case_evaluate_function=too_big,
        case_judge_function=candidate._case_judge_function,
        mutate_function=candidate._mutate_function,
        crossover_function=candidate._crossover_function,
    )

    with pytest.raises(ValueError, match="outside the declared fitness_range"):
        asyncio.run(Population([broken]).evaluate_population())


def test_the_panel_experiment_runs_offline_with_every_call_accounted_by_role():
    llm = FakeChatModel()
    engine = build_synthetic_panel_experiment(
        llm,
        panel=synthetic_panel("validation"),
        iterations=1,
        population_size=3,
        evaluation_policy=BoundedEvaluation(2),
        replacement_policy=truncation_replacement(3),
    ).build()

    population = engine.run()

    assert all(g.evaluation == pytest.approx(69.93434873949579 + JUDGE_PART) for g in population.population)
    roles = {call.role for call in engine.progress.calls}
    assert {"generation", "judge"} <= roles


def test_splits_are_disjoint_families_for_both_tasks():
    synthetic = [synthetic_panel(split) for split in ("train", "validation", "test")]
    haiku = [haiku_panel(split) for split in ("train", "validation", "test")]

    assert_disjoint_groups(*synthetic)
    assert_disjoint_groups(*haiku)
    assert [len(p.cases) for p in haiku] == [10, 5, 15]
    assert all(len(p.cases) >= 2 for p in synthetic)
    assert len({t for themes in THEME_SPLITS.values() for t in themes}) == 30
