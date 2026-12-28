"""Policies that decide which genomes survive a generation transition."""

from __future__ import annotations

from genai_opt.optimizer_engine.population import Population
from genai_opt.optimizer_engine.utils.types import Types as T

ReplacementPolicy = T.ReplacementPolicy


def generational_replacement() -> T.ReplacementPolicy:
    """Replace the current generation with all offspring, as the engine did originally."""

    def replace(current: T.Population, offspring: T.Population) -> T.Population:
        return offspring

    return replace


def elitist_replacement(elite_count: int) -> T.ReplacementPolicy:
    """Keep the best parents unchanged and fill remaining slots with the best offspring.

    The resulting population has the same size as ``current``. Both populations
    must already have fitness values. Elites keep their existing invocation and
    evaluation, so combine this policy with ``reuse_evaluations=True`` when a
    fresh sample for those parents is not desired.

    Args:
        elite_count: Number of top-scoring parents to preserve. Must be positive
            and no greater than the current population size.

    Returns:
        A replacement policy suitable for ``Engine`` or ``ExperimentBuilder``.

    Raises:
        ValueError: If ``elite_count`` is not positive, the population is too
            small, there are not enough offspring, or any candidate is unevaluated.
    """
    if elite_count <= 0:
        raise ValueError("elite_count must be positive")

    def replace(current: T.Population, offspring: T.Population) -> T.Population:
        population_size = current.get_genome_count()
        if elite_count > population_size:
            raise ValueError("elite_count cannot exceed the current population size")
        offspring_needed = population_size - elite_count
        if offspring.get_genome_count() < offspring_needed:
            raise ValueError("offspring population does not contain enough genomes to fill the next generation")

        try:
            elites = sorted(current.population, key=lambda genome: genome.evaluation, reverse=True)[:elite_count]
            best_offspring = sorted(offspring.population, key=lambda genome: genome.evaluation, reverse=True)[
                :offspring_needed
            ]
        except ValueError as error:
            raise ValueError("replacement requires every parent and offspring to be evaluated") from error

        return Population([*elites, *best_offspring])

    return replace


class TruncationReplacement:
    """Keep the best ``population_size`` genomes of parents and offspring (μ+λ).

    Pruned genomes are skipped: they were proven unable to qualify, so they have
    no fitness and are never candidates. The ``survivor_rule`` and
    ``survivor_count`` attributes tell an evaluation policy how many survive,
    which is what makes early elimination safe.
    """

    survivor_rule = "truncation"

    def __init__(self, population_size: int | None = None):
        if population_size is not None and population_size <= 0:
            raise ValueError("population_size must be positive")
        self.survivor_count = population_size

    def __call__(self, current: T.Population, offspring: T.Population) -> T.Population:
        """Return the survivors, best first."""
        target_size = self.survivor_count if self.survivor_count is not None else current.get_genome_count()
        candidates = [g for g in current.population + offspring.population if not g.is_pruned]
        if len(candidates) < target_size:
            raise ValueError("combined populations do not contain enough genomes")
        try:
            survivors = sorted(candidates, key=lambda genome: genome.evaluation, reverse=True)[:target_size]
        except ValueError as error:
            raise ValueError("replacement requires every parent and offspring to be evaluated") from error
        return Population(survivors)


def truncation_replacement(population_size: int | None = None) -> T.ReplacementPolicy:
    """Select the highest-fitness genomes from parents and offspring (μ+λ).

    Genomes pruned by :class:`~genai_opt.optimizer_engine.evaluation_policy.BoundedEvaluation`
    are ignored.

    Args:
        population_size: Number of survivors. Defaults to the current population
            size.

    Returns:
        A replacement policy that selects from the union of both populations.

    Raises:
        ValueError: If ``population_size`` is not positive, there are not enough
            candidates, or any candidate is unevaluated.
    """
    return TruncationReplacement(population_size)
