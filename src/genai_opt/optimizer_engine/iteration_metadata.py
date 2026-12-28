"""Statistics reported for one phase of one iteration."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Generic

from genai_opt.optimizer_engine.budget import ProviderCall, UsageSummary
from genai_opt.optimizer_engine.engine_state import IterationPhase
from genai_opt.optimizer_engine.operation import Operation, OperationKind
from genai_opt.optimizer_engine.utils.typevars import Inv, P

if TYPE_CHECKING:
    from genai_opt.optimizer_engine.population import Population


@dataclass
class PhenotypeState(Generic[P, Inv]):
    """A snapshot of one genome, without the genome's behavior.

    Attributes:
        phenotype: The representation being optimized.
        fitness: The genome's score, or ``None`` if it was not evaluated yet.
        invocation: The invocation output, or ``None`` if it was not invoked yet.
    """

    phenotype: P
    fitness: float | None = None
    invocation: Inv | None = None
    genome_id: str | None = None
    parent_ids: list[str] = field(default_factory=list)
    operator_name: str = "seed"
    generation_created: int = 0
    evaluation_status: str = "pending"
    pruned: dict[str, Any] | None = None


@dataclass
class IterationMetadata(Generic[P, Inv]):
    """What happened during one phase: the population snapshot and its operations.

    Returned by ``Engine.step()`` and handed to experiment controllers and
    checkpointers. The cost and token totals come from the operations, so they
    cover only the model calls made in this phase.

    Attributes:
        iteration: The iteration this phase belongs to.
        phase: Which phase ran, or ``None`` when not attributed to one.
        phenotype_states: A snapshot of the population the phase touched.
        operations: Operations performed during the phase.
    """

    iteration: int
    phase: IterationPhase | None = None
    phenotype_states: list[PhenotypeState[P, Inv]] = field(default_factory=list)
    operations: list[Operation] = field(default_factory=list)
    provider_calls: list[ProviderCall] = field(default_factory=list)
    wall_clock_seconds: float = 0.0
    reused_count: int = 0
    interrupted_count: int = 0
    local_count: int = 0
    complete_count: int = 0
    pruned_count: int = 0
    skipped_stages: int = 0
    stop_reason: str | None = None

    @property
    def usage(self) -> UsageSummary:
        """Measured provider totals, including attempts that failed to parse."""
        return UsageSummary.from_calls(self.provider_calls)

    def report_fields(self) -> dict[str, Any]:
        """Shared JSON fields for persisted and live phase reports."""
        return {
            "usage": self.usage.model_dump(mode="json"),
            "wall_clock_seconds": self.wall_clock_seconds,
            "reused_count": self.reused_count,
            "interrupted_count": self.interrupted_count,
            "local_count": self.local_count,
            "complete_count": self.complete_count,
            "pruned_count": self.pruned_count,
            "skipped_stages": self.skipped_stages,
            "stop_reason": self.stop_reason,
        }

    @property
    def total_tokens(self) -> int:
        """Tokens used by this phase's model calls."""
        if self.provider_calls:
            usage = self.usage
            return usage.tokens_in + usage.tokens_out
        return sum(operation.tokens for operation in self.operations)

    @property
    def total_cost(self) -> float:
        """Cost of this phase, counting only operations that reported one."""
        if self.provider_calls:
            return float(self.usage.cost_usd)
        return sum(operation.cost for operation in self.operations)

    @property
    def total_duration_seconds(self) -> float:
        """Summed operation durations.

        Operations run concurrently, so this exceeds the phase's wall-clock time.
        """
        return sum(operation.duration_seconds for operation in self.operations)

    def tokens_by_kind(self, kind: OperationKind) -> int:
        """Tokens used by operations of one kind, such as ``"evaluate"``."""
        return sum(operation.tokens for operation in self.operations if operation.kind == kind)

    def duration_by_kind(self, kind: OperationKind) -> float:
        """Summed duration of operations of one kind, such as ``"mutation"``."""
        return sum(operation.duration_seconds for operation in self.operations if operation.kind == kind)

    @classmethod
    def from_population(
        cls,
        iteration: int,
        population: Population[P, Inv],
        operations: list[Operation],
        phase: IterationPhase | None = None,
    ) -> IterationMetadata[P, Inv]:
        """Snapshot a population into metadata.

        Genomes that have not been invoked or evaluated yet are recorded with
        ``None`` rather than raising, so a phase can be reported mid-iteration.

        Args:
            iteration: The current iteration number.
            population: The population to snapshot.
            operations: Operations performed during the phase.
            phase: Which phase this describes.

        Returns:
            The assembled metadata.
        """
        phenotype_states: list[PhenotypeState[P, Inv]] = []
        for genome in population.population:
            fitness: float | None = None
            invocation: Inv | None = None
            try:
                fitness = genome.evaluation
            except ValueError:
                pass
            try:
                invocation = genome.invocation
            except ValueError:
                pass
            phenotype_states.append(
                PhenotypeState(
                    phenotype=genome.phenotype,
                    genome_id=genome.genome_id,
                    parent_ids=genome.parent_ids,
                    operator_name=genome.operator_name,
                    generation_created=genome.generation_created,
                    evaluation_status=genome.evaluation_status.value,
                    pruned=genome.pruned.model_dump(mode="json") if genome.pruned is not None else None,
                    fitness=fitness,
                    invocation=invocation,
                )
            )
        return cls(
            iteration=iteration,
            phase=phase,
            phenotype_states=phenotype_states,
            operations=operations,
        )
