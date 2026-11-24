"""Tests for combining named evaluators into one fitness score."""

import asyncio

import pytest

from genai_opt.adapters.langchain_agent_genome.functions import evaluate_many_function
from genai_opt.optimizer_engine.utils.timed_operation import AdapterResult


def test_evaluate_many_sums_scores_by_default():
    async def proximity(_: object) -> AdapterResult[float]:
        return AdapterResult(40.0, raw={"similarities": [0.4]})

    async def judge(_: object) -> float:
        return 60.0

    evaluate = evaluate_many_function({"proximity": proximity, "judge": judge})
    result = asyncio.run(evaluate(object()))

    assert result.value == 100.0
    assert result.raw == {
        "scores": {"proximity": 40.0, "judge": 60.0},
        "raws": {"proximity": {"similarities": [0.4]}, "judge": None},
    }


def test_evaluate_many_applies_combiner_to_score_dict():
    async def left(_: object) -> float:
        return 2.0

    async def right(_: object) -> float:
        return 8.0

    evaluate = evaluate_many_function(
        {"left": left, "right": right},
        combiner=lambda scores: scores["left"] / scores["right"],
    )

    assert asyncio.run(evaluate(object())).value == 0.25


def test_evaluate_many_rejects_empty_evaluators():
    with pytest.raises(ValueError, match="evaluators must not be empty"):
        evaluate_many_function({})
