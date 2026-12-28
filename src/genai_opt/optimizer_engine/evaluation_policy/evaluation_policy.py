"""Plan evaluation work independently of scheduling and reporting."""

from collections.abc import Sequence
from typing import Protocol

from genai_opt.optimizer_engine.genome import Genome
from genai_opt.optimizer_engine.utils.typevars import Inv, P


class EvaluationPolicy(Protocol):
    """Select the work for one population or offspring evaluation phase."""

    def plan(self, genomes: Sequence[Genome[P, Inv]]) -> Sequence[Genome[P, Inv]]:
        """Return the genomes to invoke and score, without modifying them.

        Select each genome at most once. Omitted genomes must already have
        usable results because selection and replacement read their fitness.
        """
        ...


class FullEvaluation:
    """Take a fresh sample for every genome, including previously scored ones."""

    def plan(self, genomes: Sequence[Genome[P, Inv]]) -> Sequence[Genome[P, Inv]]:
        """Select the entire generation."""
        return genomes


class ReuseEvaluation:
    """Keep complete results when the task and scoring setup are unchanged."""

    def plan(self, genomes: Sequence[Genome[P, Inv]]) -> Sequence[Genome[P, Inv]]:
        """Select genomes missing either the invocation or its fitness."""
        return [genome for genome in genomes if not genome.has_complete_evaluation]


def _resolve_policy(policy: EvaluationPolicy | None, reuse: bool) -> EvaluationPolicy:
    if policy is None:
        return ReuseEvaluation() if reuse else FullEvaluation()
    if reuse and not isinstance(policy, ReuseEvaluation):
        raise ValueError("reuse_evaluations=True (skip_evaluated=True) requires ReuseEvaluation")
    return policy


class _EvaluationConfig:
    """Keep the legacy writable flag in sync with the configured policy."""

    def __init__(self, evaluation_policy: EvaluationPolicy | None, reuse_evaluations: bool):
        self.evaluation_policy = _resolve_policy(evaluation_policy, reuse_evaluations)

    @property
    def reuse_evaluations(self) -> bool:
        """Whether the engine or builder uses the reuse policy."""
        return isinstance(self.evaluation_policy, ReuseEvaluation)

    @reuse_evaluations.setter
    def reuse_evaluations(self, value: bool) -> None:
        self.evaluation_policy = _resolve_policy(None, value)
