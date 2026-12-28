"""Evaluation that spends extra samples where the survivor choice is still uncertain."""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

from genai_opt.optimizer_engine.evaluation_policy.evaluation_policy import ReuseEvaluation
from genai_opt.optimizer_engine.genome import Genome

# Value of IterationPhase.EVALUATE_OFFSPRING; see bounded.py for why it is not imported.
_OFFSPRING_PHASE = "evaluate_offspring"


@dataclass(frozen=True)
class SampleDecision:
    """Why one genome received one more sample of one case.

    Attributes:
        genome_id: The genome that gets the sample.
        case_id: The case that is sampled again.
        reason: ``contested`` (close to the survivor boundary) or ``leader``
            (a top genome with too few samples).
        score: The genome's mean score when the decision was taken.
        boundary: The score separating survivors from the rest at that moment.
        standard_error: The uncertainty used for the decision.
        samples: How many samples of that case the genome already had.
        round: Round of the decision within its phase.
        iteration: Iteration of the decision.
    """

    genome_id: str
    case_id: str
    reason: str
    score: float
    boundary: float
    standard_error: float
    samples: int
    round: int
    iteration: int

    def describe(self) -> str:
        """The decision as one human readable line, also stored with the sample."""
        return (
            f"{self.reason}: score {self.score:.2f}, boundary {self.boundary:.2f}, "
            f"se {self.standard_error:.2f}, samples of case {self.samples}, round {self.round}"
        )


def _counts(genome: Genome[Any, Any]) -> dict[str, int]:
    return {case_id: len(scores) for case_id, scores in (genome.sample_scores() or {}).items()}


class AdaptiveEvaluation(ReuseEvaluation):
    """Reuse stored results, then re-sample the candidates the choice depends on.

    Every candidate is first scored once on every case of the shared panel. With
    μ+λ survivor selection (``truncation_replacement(k)``) the policy then
    repeatedly looks at the *boundary*, the midpoint between the k-th and the
    (k+1)-th best mean score, and gives one more sample of the same case to every
    genome that is contested, parents included, until the limits are reached:

    * a genome is *contested* when its distance to the boundary is at most
      ``window`` plus its standard error;
    * the best ``leader_count`` genomes are *leaders* and get at least
      ``leader_min_samples`` samples of every case, so one lucky score cannot decide;
    * no case of a genome is sampled more than ``max_samples`` times, at most
      ``max_rounds`` rounds run per phase, and ``max_extra_samples`` bounds the extra
      samples of a phase.

    The standard error never assumes zero variance after a single sample: the
    within-case variance is pooled over every genome that has repeated samples, and
    ``prior_sd`` ** 2 is used until there are any.

    There is no guarantee that the selected TOP-K equals that of full evaluation;
    the policy trades samples for a more reliable choice. It is a separate
    method from :class:`~genai_opt.optimizer_engine.evaluation_policy.BoundedEvaluation` and
    the two are not combined.

    Args:
        max_samples: Upper limit of samples per case and genome.
        window: Half-width, in fitness points, of the band around the boundary.
        leader_count: How many top genomes are checked as leaders.
        leader_min_samples: Samples per case a leader should have.
        max_rounds: Limit of sampling rounds in one phase.
        max_extra_samples: Optional limit of extra samples in one phase.
        prior_sd: Within-case standard deviation assumed before any is measured.
    """

    def __init__(
        self,
        max_samples: int = 3,
        window: float = 5.0,
        leader_count: int = 1,
        leader_min_samples: int = 2,
        max_rounds: int = 10,
        max_extra_samples: int | None = None,
        prior_sd: float = 10.0,
    ):
        if max_samples < 1 or leader_min_samples < 1 or max_rounds < 0 or leader_count < 0:
            raise ValueError("Adaptive limits must be positive")
        if leader_min_samples > max_samples:
            raise ValueError("leader_min_samples cannot exceed max_samples")
        if window < 0 or prior_sd <= 0:
            raise ValueError("window must not be negative and prior_sd must be positive")
        self.max_samples = max_samples
        self.window = window
        self.leader_count = leader_count
        self.leader_min_samples = leader_min_samples
        self.max_rounds = max_rounds
        self.max_extra_samples = max_extra_samples
        self.prior_sd = prior_sd
        self.decisions: list[SampleDecision] = []

    def _settings(self) -> dict[str, Any]:
        return {
            "max_samples": self.max_samples,
            "window": self.window,
            "leader_count": self.leader_count,
            "leader_min_samples": self.leader_min_samples,
            "max_rounds": self.max_rounds,
            "max_extra_samples": self.max_extra_samples,
            "prior_sd": self.prior_sd,
        }

    def state_dict(self) -> dict[str, Any]:
        """The settings that must not change between a run and its resume."""
        return self._settings()

    def load_state_dict(self, values: dict[str, Any]) -> None:
        """Refuse to resume with different limits, which would change the spending."""
        if values != self._settings():
            raise ValueError("Incompatible checkpoint AdaptiveEvaluation settings")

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

        Args:
            genomes: The population being evaluated.
            phase: Evaluation phase name. Extra samples are only taken for offspring.
            iteration: Iteration, recorded in the decisions.
            incumbents: Genomes the offspring compete with.
            survivors: How many survive, or ``None`` when no boundary exists.
        """
        pending = [genome for genome in genomes if not genome.is_resolved]
        while pending:
            yield pending
            pending = [genome for genome in pending if not genome.is_resolved]
        if phase != _OFFSPRING_PHASE or not survivors:
            return

        extra = 0
        for round_number in range(1, self.max_rounds + 1):
            pool = [g for g in [*incumbents, *genomes] if g.has_complete_evaluation and g.sample_scores() is not None]
            chosen = self._choose(pool, survivors, round_number, iteration)
            if not chosen:
                return
            if self.max_extra_samples is not None:
                chosen = chosen[: max(self.max_extra_samples - extra, 0)]
                if not chosen:
                    return
            for genome, decision in chosen:
                genome.request_sample(decision.case_id, decision.describe())
                self.decisions.append(decision)
            extra += len(chosen)
            batch = [genome for genome, _ in chosen]
            while batch:
                yield batch
                batch = [genome for genome in batch if not genome.is_resolved]

    def _choose(
        self, pool: list[Genome[Any, Any]], k: int, round_number: int, iteration: int
    ) -> list[tuple[Genome[Any, Any], SampleDecision]]:
        if len(pool) <= k:
            return []
        ranked = sorted(pool, key=lambda g: g.evaluation, reverse=True)
        boundary = (ranked[k - 1].evaluation + ranked[k].evaluation) / 2
        pooled = self._pooled_variance(pool)
        wanted: dict[int, tuple[Genome[Any, Any], str, float]] = {}
        for rank, genome in enumerate(ranked):
            error = self._standard_error(genome, pooled)
            counts = _counts(genome)
            if rank < self.leader_count and min(counts.values()) < self.leader_min_samples:
                wanted[id(genome)] = (genome, "leader", error)
            elif abs(genome.evaluation - boundary) <= self.window + error:
                wanted[id(genome)] = (genome, "contested", error)
        wanted = {key: item for key, item in wanted.items() if min(_counts(item[0]).values()) < self.max_samples}
        if not wanted:
            return []

        case_id = self._case_to_sample([genome for genome, _, _ in wanted.values()])
        if case_id is None:
            return []
        chosen = []
        for genome, reason, error in wanted.values():
            counts = _counts(genome)
            if counts[case_id] >= self.max_samples:
                continue
            chosen.append(
                (
                    genome,
                    SampleDecision(
                        genome_id=genome.genome_id,
                        case_id=case_id,
                        reason=reason,
                        score=genome.evaluation,
                        boundary=boundary,
                        standard_error=error,
                        samples=counts[case_id],
                        round=round_number,
                        iteration=iteration,
                    ),
                )
            )
        return chosen

    def _case_to_sample(self, genomes: list[Genome[Any, Any]]) -> str | None:
        """The case with the fewest samples across the compared genomes, so pairs share a case."""
        counts = [_counts(genome) for genome in genomes]
        best: tuple[int, int] | None = None
        best_case: str | None = None
        for index, case_id in enumerate(counts[0]):
            totals = [c[case_id] for c in counts]
            if min(totals) >= self.max_samples:
                continue
            key = (sum(totals), index)
            if best is None or key < best:
                best, best_case = key, case_id
        return best_case

    def _pooled_variance(self, pool: list[Genome[Any, Any]]) -> float:
        total, degrees = 0.0, 0
        for genome in pool:
            for scores in (genome.sample_scores() or {}).values():
                if len(scores) > 1:
                    mean = sum(scores) / len(scores)
                    total += sum((s - mean) ** 2 for s in scores)
                    degrees += len(scores) - 1
        return total / degrees if degrees else self.prior_sd**2

    @staticmethod
    def _standard_error(genome: Genome[Any, Any], variance: float) -> float:
        counts = _counts(genome).values()
        return math.sqrt(sum(variance / n for n in counts if n) / len(counts) ** 2)
