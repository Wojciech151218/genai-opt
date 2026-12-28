"""Evaluation that skips work which cannot change who survives."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

from genai_opt.optimizer_engine.evaluation_policy.evaluation_policy import ReuseEvaluation
from genai_opt.optimizer_engine.genome import Genome
from genai_opt.optimizer_engine.history import PruneRecord

# Value of IterationPhase.EVALUATE_OFFSPRING. Not imported: engine_state imports the population,
# which imports this package.
_OFFSPRING_PHASE = "evaluate_offspring"

# Floating point slack so an exact tie is never mistaken for "strictly below".
_TIE_SLACK = 1e-9


class BoundedEvaluation(ReuseEvaluation):
    """Reuse stored results and stop evaluating candidates that cannot qualify.

    A genome that declares a ``fitness_range`` and evaluates in stages always
    knows the best fitness it could still reach, its *upper bound* ``U``. With
    μ+λ survivor selection (:func:`~genai_opt.optimizer_engine.replacement_policy.truncation_replacement`)
    the ``k`` best of parents and offspring survive. A candidate is dropped when
    ``U`` is strictly below ``T``, the k-th best fitness among the complete
    results so far, because at least ``k`` complete candidates already beat it
    whatever its remaining stages would score. A tie is never pruned.

    Work is done in batches, the candidates with the highest upper bound first,
    and ``T`` is recomputed after every batch. Pruning only happens when the
    offspring are evaluated against parents that already have a fitness. In
    every other situation, including a replacement policy that is not μ+λ and
    genomes with no declared range, the policy behaves like
    :class:`~genai_opt.optimizer_engine.evaluation_policy.ReuseEvaluation`.

    The guarantee: for fixed stage scores the survivors, and their fitness, are
    the same as with full evaluation. A pruned genome carries a
    :class:`~genai_opt.optimizer_engine.history.PruneRecord` and no fitness.

    Args:
        batch_size: How many candidates advance one stage per round when pruning
            is possible. Smaller batches prune more but run less in parallel.
    """

    def __init__(self, batch_size: int = 4):
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        self.batch_size = batch_size

    def state_dict(self) -> dict[str, Any]:
        """The setting that must not change between a run and its resume."""
        return {"batch_size": self.batch_size}

    def load_state_dict(self, values: dict[str, Any]) -> None:
        """Refuse to resume with a different batch size, which changes the savings."""
        if values.get("batch_size") != self.batch_size:
            raise ValueError("Incompatible checkpoint BoundedEvaluation batch_size")

    def rounds(
        self,
        genomes: Sequence[Genome[Any, Any]],
        *,
        phase: str,
        iteration: int,
        incumbents: Sequence[Genome[Any, Any]],
        survivors: int | None,
    ) -> Iterator[list[Genome[Any, Any]]]:
        """Yield the genomes to advance by one stage, one round at a time.

        The caller must finish a round before asking for the next one, because
        the decision reads the results of the previous round.

        Args:
            genomes: The population being evaluated.
            phase: Evaluation phase name. Only offspring are ever pruned.
            iteration: Iteration, recorded in prune records.
            incumbents: Genomes the offspring compete with.
            survivors: How many survive, or ``None`` when pruning is not allowed.
        """
        pending = [genome for genome in genomes if not genome.is_resolved]
        can_prune = phase == _OFFSPRING_PHASE and survivors is not None and survivors > 0
        base_scores = [g.evaluation for g in incumbents if g.has_complete_evaluation] if can_prune else []

        while pending:
            if can_prune:
                assert survivors is not None
                scores = base_scores + [g.evaluation for g in genomes if g.has_complete_evaluation]
                threshold = _kth_best(scores, survivors)
                if threshold is not None:
                    pending = self._prune(pending, threshold, iteration, phase)
                if not pending:
                    return
                ranked = sorted(enumerate(pending), key=lambda item: (-item[1].evaluation_bounds()[1], item[0]))
                batch = [genome for _, genome in ranked[: self.batch_size]]
            else:
                batch = list(pending)
            progress = {id(genome): genome.stages_done() for genome in batch}
            yield batch
            if any(not g.is_resolved and g.stages_done() <= progress[id(g)] for g in batch):
                raise RuntimeError("A genome did not advance during its evaluation round")
            pending = [genome for genome in pending if not genome.is_resolved]

    @staticmethod
    def _prune(pending: list[Genome[Any, Any]], threshold: float, iteration: int, phase: str) -> list[Genome[Any, Any]]:
        kept = []
        for genome in pending:
            upper = genome.evaluation_bounds()[1]
            if upper + _TIE_SLACK < threshold:
                genome._prune(
                    PruneRecord(
                        upper_bound=upper,
                        threshold=threshold,
                        iteration=iteration,
                        phase=phase,
                        skipped_stages=genome.stage_count - genome.stages_done(),
                    )
                )
            else:
                kept.append(genome)
        return kept


def _kth_best(scores: list[float], k: int) -> float | None:
    if len(scores) < k:
        return None
    return sorted(scores, reverse=True)[k - 1]
