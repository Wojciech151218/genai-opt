"""The base class every optimization candidate derives from."""

from __future__ import annotations

import json
import math
import time
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, ClassVar, Generic, Self
from uuid import uuid4

from genai_opt.optimizer_engine.budget.manager import finish_operation, operation_scope
from genai_opt.optimizer_engine.history import EvaluationContext, EvaluationStatus, PruneRecord, _active_trial
from genai_opt.optimizer_engine.operation import Operation, OperationKind
from genai_opt.optimizer_engine.serialization import serialize_value, type_path
from genai_opt.optimizer_engine.utils.typevars import Inv, P

_GENOME_REGISTRY: dict[str, type[Genome[Any, Any]]] = {}

_RANGE_TOLERANCE = 1e-9


@dataclass
class StageOutcome:
    """What one evaluation stage produced, for the trial history.

    Attributes:
        response: The stage's invocation output.
        score: The score the stage contributed. For a single stage genome this
            is the fitness itself.
        diagnostics: Free-form details such as which rubric parts fired.
    """

    response: Any = None
    score: float | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)


Emit = Callable[[Operation], Awaitable[None]]


class Genome(ABC, Generic[P, Inv]):
    """One candidate solution, and the four operations the engine performs on it.

    A genome carries a ``phenotype`` (the representation being optimized) and
    knows how to :meth:`invoke` it, :meth:`evaluate` the result into a fitness,
    and produce children by :meth:`mutate` and :meth:`crossover`. Invocation is
    kept separate from evaluation because for LLM work the two are distinct
    calls, and only the invocation output is worth serializing.

    Two generic parameters describe a subclass: ``P`` is the phenotype type and
    ``Inv`` the type produced by invoking it.

    Every concrete subclass is registered automatically when it is defined, so
    :meth:`from_json` can route a checkpoint back to the right class without the
    caller naming it.

    Args:
        phenotype: The representation being optimized.
    """

    genome_type: ClassVar[str | None] = None
    fitness_range: ClassVar[tuple[float, float] | None] = None
    """Declared inclusive bounds of the fitness, or ``None`` when unknown.

    A declared range is what makes early elimination safe, so it is enforced: a
    score outside it raises instead of silently invalidating the elimination.
    """

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if not getattr(cls, "__abstractmethods__", None):
            _GENOME_REGISTRY[type_path(cls)] = cls

    def __init__(self, phenotype: P):
        self.phenotype = phenotype
        self.genome_id = str(uuid4())
        self.parent_ids: list[str] = []
        self.operator_name = "seed"
        self.generation_created = 0
        self._evaluated_variant: str | None = None
        self.evaluation_context: EvaluationContext | None = None
        self._evaluation: float | None = None
        self._invocation: Inv | None = None
        self._pruned: PruneRecord | None = None

    def to_json(self) -> dict[str, Any]:
        """Serialize this genome for a checkpoint.

        Subclasses should extend the result rather than replace it, as in
        ``{**super().to_json(), "target": self.target}``, so the type tag and
        runtime state survive.
        """
        return {
            "genome_type": type_path(self.__class__),
            "phenotype": self.snapshot_phenotype(),
            "genome_id": self.genome_id,
            "parent_ids": self.parent_ids,
            "operator_name": self.operator_name,
            "generation_created": self.generation_created,
            "evaluated_variant": self._evaluated_variant,
            "evaluation_context": serialize_value(self.evaluation_context),
            "evaluation": self._evaluation,
            "invocation": serialize_value(self._invocation),
            "pruned": self._pruned.model_dump(mode="json") if self._pruned is not None else None,
        }

    def snapshot_phenotype(self) -> Any:
        """Return the public candidate representation, excluding runtime clients."""
        return serialize_value(self.phenotype)

    def variant(self) -> str:
        """Identify changes to a candidate even if it was edited in place."""
        return json.dumps(self.snapshot_phenotype(), sort_keys=True, ensure_ascii=False, default=str)

    @classmethod
    def from_json(cls, data: dict[str, Any], **context: Any) -> Self:
        """Rebuild a genome from a checkpoint payload.

        The payload's type tag decides which registered subclass is used, so
        calling this on :class:`Genome` itself is enough to restore a mixed
        population.

        Args:
            data: A payload previously produced by :meth:`to_json`.
            **context: Collaborators that cannot be serialized, such as a chat
                model or the evaluation function, forwarded to the subclass.

        Returns:
            The restored genome, including any stored fitness and invocation.

        Raises:
            ValueError: If the payload carries no genome type, or names one that
                is not registered. The latter usually means the module defining
                that class has not been imported, or the class was renamed or
                moved since the checkpoint was written.
        """
        genome_type = data.get("genome_type")
        if not genome_type and getattr(cls, "__abstractmethods__", None):
            raise ValueError("Checkpoint genome payload is missing its genome_type")
        if genome_type and genome_type != type_path(cls):
            target = _GENOME_REGISTRY.get(genome_type)
            if target is None:
                raise ValueError(f"Unknown genome type: {genome_type}")
            return target.from_json(data, **context)  # type: ignore[return-value]
        return cls._from_json(data, **context)

    @classmethod
    def _from_json(cls, data: dict[str, Any], **context: Any) -> Self:
        """Rebuild an instance of this specific subclass.

        Override this, not :meth:`from_json`, and finish by calling
        :meth:`_restore_runtime_state` so the stored fitness and invocation come
        back too. Only needed by genomes that will be checkpointed.
        """
        raise NotImplementedError(f"{cls.__name__}._from_json() is not implemented")

    def _restore_runtime_state(self, data: dict[str, Any], invocation_schema: type[Inv] | None = None) -> None:
        """Reapply the fitness and invocation recorded in a checkpoint.

        Args:
            data: The payload being restored.
            invocation_schema: Pydantic model used to validate the stored
                invocation back into an object. Without it the raw JSON value is
                kept as-is.
        """
        self.genome_id = data.get("genome_id", self.genome_id)
        if data.get("evaluation_context") is not None:
            self.evaluation_context = EvaluationContext.model_validate(data["evaluation_context"])
        self.parent_ids = data.get("parent_ids", [])
        self.operator_name = data.get("operator_name", "seed")
        self.generation_created = data.get("generation_created", 0)
        invocation = data.get("invocation")
        if invocation is not None:
            if invocation_schema is not None and hasattr(invocation_schema, "model_validate"):
                from genai_opt.optimizer_engine.serialization import deserialize_value

                invocation = deserialize_value(invocation_schema, invocation)
            self._set_invocation(invocation)

        evaluation = data.get("evaluation")
        if evaluation is not None:
            self._set_evaluation(float(evaluation))
            self._evaluated_variant = data.get("evaluated_variant")
        if data.get("pruned") is not None:
            self._pruned = PruneRecord.model_validate(data["pruned"])

    @property
    def invocation(self) -> Inv:
        """The result of the most recent invocation.

        Raises:
            ValueError: If this genome has not been invoked yet.
        """
        if self._invocation is None:
            raise ValueError("Genome has not been invoked")
        return self._invocation

    @property
    def evaluation(self) -> float:
        """This genome's fitness, where higher is better.

        Raises:
            ValueError: If this genome has not been evaluated yet, or was pruned
                before a fitness existed.
        """
        if self._pruned is not None:
            raise ValueError("Genome was pruned before it was fully evaluated")
        if self._evaluation is None:
            raise ValueError("Genome has not been evaluated")
        return self._evaluation

    @property
    def has_evaluation(self) -> bool:
        """Whether this genome already has a stored fitness value."""
        return self._evaluation is not None

    @property
    def has_complete_evaluation(self) -> bool:
        """Whether the current invocation and its fitness are both available."""
        return self._invocation is not None and self.has_evaluation and self._evaluated_variant == self.variant()

    @property
    def is_pruned(self) -> bool:
        """Whether evaluation stopped early because this genome could not qualify."""
        return self._pruned is not None

    @property
    def pruned(self) -> PruneRecord | None:
        """The elimination record, if this genome was pruned."""
        return self._pruned

    @property
    def is_resolved(self) -> bool:
        """Whether no further evaluation is needed: complete or pruned."""
        return self._pruned is not None or self.has_complete_evaluation

    @property
    def evaluation_status(self) -> EvaluationStatus:
        """Pending, partial, complete or pruned."""
        if self._pruned is not None:
            return EvaluationStatus.PRUNED
        if self.has_complete_evaluation:
            return EvaluationStatus.COMPLETE
        return EvaluationStatus.PARTIAL if self.stages_done() > 0 else EvaluationStatus.PENDING

    @property
    def stage_count(self) -> int:
        """How many stages a complete evaluation consists of. One by default."""
        return 1

    def stages_done(self) -> int:
        """Stages finished in the evaluation currently in progress."""
        return 1 if self.has_complete_evaluation else 0

    def next_case_id(self) -> str | None:
        """Identifier of the case the next stage will run, if stages are per case."""
        return None

    @property
    def has_pending_stage(self) -> bool:
        """Whether another stage must run before this genome has a fitness."""
        return not self.is_resolved

    def evaluation_bounds(self) -> tuple[float, float]:
        """Lowest and highest fitness this genome can still end up with.

        Without a declared :attr:`fitness_range` nothing is known, so the upper
        bound is infinite and the genome can never be pruned.
        """
        if self.has_complete_evaluation:
            return self.evaluation, self.evaluation
        low, high = self.fitness_range or (-math.inf, math.inf)
        return low, high

    def sample_scores(self) -> dict[str, list[float]] | None:
        """Scores of every sample so far, by case, or ``None`` when the genome has no cases.

        A genome that returns this and implements :meth:`request_sample` can be
        re-sampled by :class:`~genai_opt.optimizer_engine.evaluation_policy.AdaptiveEvaluation`.
        """
        return None

    def request_sample(self, case_id: str, reason: str) -> None:
        """Queue one more independent sample of a case. Not supported by default."""
        raise NotImplementedError(f"{type(self).__name__} does not support extra samples")

    def _prune(self, record: PruneRecord) -> None:
        self._pruned = record

    def _clear_partial(self) -> None:
        """Drop stage results of an unfinished evaluation. Replace, never mutate in place."""

    def _begin_evaluation(self) -> None:
        """Start a fresh evaluation from scratch, discarding any earlier score."""
        self.reset_evaluation()

    async def _advance(self, emit: Emit) -> StageOutcome:
        """Run the next evaluation stage. A plain genome has exactly one: invoke, then score."""
        trial = _active_trial.get()
        invocation = await self._invoke()
        if trial is not None:
            trial.invocation_id = str(invocation.id)
            trial.response = serialize_value(invocation.value)
            trial.status = "invoked"
        await emit(invocation)
        evaluation = await self._evaluate()
        if trial is not None:
            trial.evaluation_id = str(evaluation.id)
        await emit(evaluation)
        return StageOutcome(response=invocation.value, score=evaluation.value, diagnostics=evaluation.diagnostics)

    def reset_invocations(self) -> None:
        """Forget the stored invocation result."""
        self._invocation = None

    def _set_invocation(self, invocation: Inv) -> None:
        # If scoring fails, the new output must never reuse the old score.
        self.reset_evaluation()
        self._invocation = invocation

    def reset_evaluation(self) -> None:
        """Forget the stored fitness, any elimination and unfinished stage results."""
        self._evaluation = None
        self._evaluated_variant = None
        self._pruned = None
        self._clear_partial()

    def _check_range(self, value: float, what: str = "fitness") -> None:
        bounds = self.fitness_range
        if bounds is not None and not bounds[0] - _RANGE_TOLERANCE <= value <= bounds[1] + _RANGE_TOLERANCE:
            raise ValueError(f"{what} {value} is outside the declared fitness_range {bounds}")

    def _set_evaluation(self, value: float) -> None:
        self._check_range(value)
        self._evaluation = value
        self._evaluated_variant = self.variant()

    @abstractmethod
    async def invoke(self) -> Operation[Inv]:
        """Run the phenotype and produce the output that will be scored.

        For an LLM genome this is the model call. The engine stores the returned
        value, so :meth:`evaluate` can score it without invoking again.
        """
        raise NotImplementedError("Genome.invoke() is not implemented")

    @abstractmethod
    async def evaluate(self) -> Operation[float]:
        """Score the stored invocation, higher being better.

        Read the output from :attr:`invocation`; the engine always invokes first.
        """
        raise NotImplementedError("Genome.evaluate() is not implemented")

    @abstractmethod
    async def mutate(self) -> Operation[Self]:
        """Return a new genome derived from this one by a random change.

        Must not modify this genome. Children start unevaluated.
        """
        raise NotImplementedError("Genome.mutate() is not implemented")

    @abstractmethod
    async def crossover(self, other: Genome[P, Inv]) -> Operation[Self]:
        """Return a new genome combining this one with ``other``.

        Must modify neither parent. Children start unevaluated.
        """
        raise NotImplementedError("Genome.crossover() is not implemented")

    async def _timed(self, operation_coroutine, kind: OperationKind) -> Operation:
        start = time.perf_counter()
        with operation_scope(self.genome_id, kind) as scope:
            trial = _active_trial.get()
            if trial and kind == "invoke":
                trial.invocation_id = scope.operation_id
            elif trial and kind == "evaluate":
                trial.evaluation_id = scope.operation_id
            operation = await operation_coroutine
        duration = time.perf_counter() - start
        operation.set_kind(kind)
        if operation.duration_seconds == 0.0:
            operation.set_duration(duration)
        finish_operation(scope, operation)
        return operation

    async def _invoke(self) -> Operation[Inv]:
        operation = await self._timed(self.invoke(), "invoke")
        self._set_invocation(operation.value)
        return operation

    async def _evaluate(self) -> Operation[float]:
        operation = await self._timed(self.evaluate(), "evaluate")
        self._set_evaluation(operation.value)
        return operation

    async def _mutate(self) -> Operation[Self]:
        operation = await self._timed(self.mutate(), "mutation")
        self._clear_inherited_result(operation.value)
        return operation

    async def _crossover(self, other: Genome[P, Inv]) -> Operation[Self]:
        operation = await self._timed(self.crossover(other), "crossover")
        self._clear_inherited_result(operation.value, other)
        return operation

    def _clear_inherited_result(self, child: Self, other: Genome[P, Inv] | None = None) -> None:
        # A copied child may carry the parent's sample. Never reset a parent in place.
        if child is not self and child is not other:
            child.genome_id = str(uuid4())
            child.parent_ids = [self.genome_id] if other is None else [self.genome_id, other.genome_id]
            child.operator_name = "mutation" if other is None else "crossover"
            child.reset_invocations()
            child.reset_evaluation()
