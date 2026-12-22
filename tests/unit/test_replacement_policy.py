"""Tests for population replacement policies."""

import asyncio
from typing import Any

import pytest
from experiments.float_genome import FloatGenome

from genai_opt.optimizer_engine import ReplacementPolicy as PublicReplacementPolicy
from genai_opt.optimizer_engine.population import Population
from genai_opt.optimizer_engine.replacement_policy import (
    elitist_replacement,
    generational_replacement,
    truncation_replacement,
)
from genai_opt.optimizer_engine.utils.types import Types as T


def test_replacement_policy_type_is_exported_from_public_api():
    assert PublicReplacementPolicy is T.ReplacementPolicy


def _evaluated_population(values: list[float]) -> Population[Any, float]:
    population = Population([FloatGenome(value, target=50.0) for value in values])
    asyncio.run(population.evaluate_population())
    return population


def test_generational_replacement_returns_only_offspring():
    parents = _evaluated_population([50.0, 0.0])
    offspring = _evaluated_population([40.0, 30.0])

    next_population = generational_replacement()(parents, offspring)

    assert next_population is offspring


def test_elitist_replacement_keeps_best_parent_and_fills_from_offspring():
    parents = _evaluated_population([50.0, 0.0, 10.0])
    offspring = _evaluated_population([40.0, 30.0, 20.0])

    next_population = elitist_replacement(elite_count=1)(parents, offspring)

    assert next_population.get_genome_count() == parents.get_genome_count()
    assert max(genome.evaluation for genome in next_population.population) == 100.0
    assert next_population.population[0] is parents.population[0]
    assert [genome.phenotype for genome in next_population.population[1:]] == [40.0, 30.0]


def test_elitist_replacement_rejects_invalid_elite_count():
    with pytest.raises(ValueError, match="elite_count must be positive"):
        elitist_replacement(0)

    parents = _evaluated_population([50.0])
    offspring = _evaluated_population([45.0])
    with pytest.raises(ValueError, match="cannot exceed"):
        elitist_replacement(2)(parents, offspring)


def test_elitist_replacement_requires_evaluated_candidates():
    parents = Population([FloatGenome(50.0)])
    offspring = _evaluated_population([40.0])

    with pytest.raises(ValueError, match="every parent and offspring"):
        elitist_replacement(1)(parents, offspring)


def test_truncation_replacement_selects_best_from_both_populations():
    parents = _evaluated_population([50.0, 0.0, 10.0])
    offspring = _evaluated_population([40.0, 30.0, 20.0])

    next_population = truncation_replacement()(parents, offspring)

    assert next_population.get_genome_count() == 3
    assert [genome.evaluation for genome in next_population.population] == [100.0, 90.0, 80.0]
    assert next_population.population[0] is parents.population[0]
    assert next_population.population[1] is offspring.population[0]


def test_truncation_replacement_validates_population_size():
    with pytest.raises(ValueError, match="population_size must be positive"):
        truncation_replacement(0)
