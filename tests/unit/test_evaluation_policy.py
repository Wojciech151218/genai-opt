"""Evaluation plans and the stored results that make reuse possible."""

import asyncio
from copy import copy

import pytest
from experiments.float_genome import FloatGenome

from genai_opt.optimizer_engine import FullEvaluation, Operation, Population, ReuseEvaluation


@pytest.mark.parametrize("policy", [FullEvaluation(), ReuseEvaluation()])
def test_empty_population_has_no_work(policy):
    assert asyncio.run(Population().evaluate_population(evaluation_policy=policy)) == []


def test_reuse_only_skips_complete_pairs_including_zero_after_restore():
    zero = FloatGenome(0.0, target=100.0)
    score_only = FloatGenome(20.0)
    response_only = FloatGenome(30.0)
    fresh = FloatGenome(40.0)
    asyncio.run(Population([zero, score_only, response_only]).evaluate_population())
    zero = FloatGenome.from_json(zero.to_json())
    score_only.reset_invocations()
    response_only.reset_evaluation()
    genomes = [zero, score_only, response_only, fresh]

    assert zero.invocation == zero.evaluation == 0.0
    assert score_only.has_evaluation and not score_only.has_complete_evaluation
    assert ReuseEvaluation().plan(genomes) == [score_only, response_only, fresh]
    assert FullEvaluation().plan(genomes) == genomes


def test_children_cannot_inherit_a_parents_cached_result_by_copying_it():
    class CopyGenome(FloatGenome):
        async def mutate(self):
            return Operation(copy(self))

        async def crossover(self, other):
            return Operation(copy(other))

    a, b = CopyGenome(10.0), CopyGenome(20.0)
    asyncio.run(Population([a, b]).evaluate_population())
    children = [asyncio.run(a._mutate()).value, asyncio.run(a._crossover(b)).value]

    for child in children:
        assert not child.has_evaluation
        with pytest.raises(ValueError, match="not been invoked"):
            _ = child.invocation
    assert ReuseEvaluation().plan([a, b, *children]) == children
