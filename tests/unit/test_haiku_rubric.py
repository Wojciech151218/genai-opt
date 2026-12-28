"""The haiku fitness is a 0-100 rubric; a wrong form scores zero without asking the judge."""

import asyncio
import random

import pytest
from experiments.haiku_experiment import (
    FITNESS_RANGE,
    RUBRIC_WEIGHTS,
    HaikuEvaluation,
    HaikuOutput,
    build_haiku_panel_experiment,
    build_haiku_task_message,
    evaluate_haiku_function,
    haiku_panel,
    haiku_theme,
    rubric_score,
)
from langchain_core.runnables import RunnableLambda

from fakes import MALFORMED_HAIKU, VALID_HAIKU, FakeChatModel
from genai_opt.optimizer_engine import BoundedEvaluation
from genai_opt.optimizer_engine.replacement_policy import truncation_replacement


def _rubric(p=0, c=0, t=0, o=0):
    return HaikuEvaluation(cultural_reference=[], poetic_quality=p, cultural_relevance=c, theme_fit=t, originality=o)


def test_the_weights_sum_to_one_and_the_range_is_zero_to_one_hundred():
    assert sum(RUBRIC_WEIGHTS.values()) == pytest.approx(1.0)
    assert FITNESS_RANGE == (0.0, 100.0)


@pytest.mark.parametrize(
    "scores, expected",
    [
        ((0, 0, 0, 0), 0.0),
        ((100, 100, 100, 100), 100.0),
        ((100, 0, 0, 0), 40.0),
        ((0, 100, 0, 0), 30.0),
        ((0, 0, 100, 0), 20.0),
        ((0, 0, 0, 100), 10.0),
    ],
)
def test_rubric_extremes_and_weights(scores, expected):
    assert rubric_score(_rubric(*scores)) == pytest.approx(expected)


def test_a_wrong_syllable_pattern_scores_zero_without_calling_the_judge():
    llm = FakeChatModel()
    result = asyncio.run(evaluate_haiku_function(llm, "hanami")(MALFORMED_HAIKU))

    assert result.value == 0.0 and result.diagnostics["valid_structure"] is False
    assert llm.requested_schemas == []


def test_the_judge_receives_the_topic_and_the_poem():
    seen = []

    class Recording(FakeChatModel):
        def with_structured_output(self, schema, **kwargs):
            inner = super().with_structured_output(schema, **kwargs)

            def record(prompt_value):
                seen.append(prompt_value.to_string())
                return inner.invoke(prompt_value)

            return RunnableLambda(record)

    asyncio.run(evaluate_haiku_function(Recording(), "tsukimi (autumn moon viewing)")(VALID_HAIKU))

    assert len(seen) == 1
    assert "tsukimi (autumn moon viewing)" in seen[0] and "An old silent pond" in seen[0]


def test_a_valid_haiku_is_scored_by_the_weighted_rubric_and_exposes_its_parts():
    result = asyncio.run(evaluate_haiku_function(FakeChatModel(), "hanami")(VALID_HAIKU))

    assert result.value == pytest.approx(60.0)
    assert result.diagnostics["poetic_quality"] == 60 and result.diagnostics["valid_structure"] is True


def test_the_theme_is_recovered_from_a_task_message():
    assert haiku_theme(build_haiku_task_message("yuki (first snow)")) == "yuki (first snow)"


def test_the_haiku_panel_has_one_group_per_theme_and_a_stable_fingerprint():
    panel = haiku_panel(repeats=2)
    assert len({c.group for c in panel.cases}) == len(panel.cases)
    assert panel.fingerprint() == haiku_panel(repeats=2).fingerprint() != haiku_panel(repeats=3).fingerprint()


def test_output_schema_still_describes_three_lines():
    assert set(HaikuOutput.model_fields) == {"line_one", "line_two", "line_three"}


def test_the_haiku_panel_experiment_runs_offline_with_bounded_evaluation():
    random.seed(0)
    panel = haiku_panel(themes=("hanami", "tsukimi"))
    engine = (
        build_haiku_panel_experiment(
            FakeChatModel(),
            panel=panel,
            iterations=2,
            population_size=4,
            evaluation_policy=BoundedEvaluation(batch_size=2),
            replacement_policy=truncation_replacement(4),
        )
        .build()
        .run()
    )

    assert engine.get_genome_count() == 4
    assert all(g.evaluation == pytest.approx(60.0) for g in engine.population)
