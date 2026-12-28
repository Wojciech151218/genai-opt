"""Serializable experiment settings, lineage and measurements."""

from __future__ import annotations

import random
from contextvars import ContextVar
from enum import StrEnum
from statistics import mean, variance
from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator

from genai_opt.optimizer_engine.budget import ExperimentBudget, PriceBook, ProviderCall

_random_source: ContextVar[random.Random | None] = ContextVar("random_source", default=None)


def experiment_random() -> Any:
    """Use the run's generator inside an engine, Python's default otherwise."""
    return _random_source.get() or random


class EvaluationContext(BaseModel, frozen=True, extra="forbid"):
    """Public, non-secret inputs that determine whether scores are comparable."""

    task_id: str = Field(min_length=1)
    task_text: str = ""
    dataset_version: str = "1"
    split: Literal["train", "validation", "test"] = "train"
    model: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    judge: str | None = None
    rubric_version: str = "1"
    schema_version: str = "1"

    def check(self, actual: EvaluationContext) -> None:
        """Reject differences before starting any new work."""
        changed = [k for k in type(self).model_fields if getattr(self, k) != getattr(actual, k)]
        if changed:
            raise ValueError(f"Incompatible evaluation context: {', '.join(changed)}")


class Trial(BaseModel):
    """One real sample, including interrupted trials; reuse adds no sample."""

    genome_id: str
    case_id: str
    attempt: int
    iteration: int
    phase: str
    variant: str
    status: Literal["started", "invoked", "complete", "failed", "interrupted"] = "started"
    invocation_id: str | None = None
    evaluation_id: str | None = None
    response: Any = None
    score: float | None = None
    diagnostics: dict[str, Any] = Field(default_factory=dict)


_active_trial: ContextVar[Trial | None] = ContextVar("active_trial", default=None)


class EvaluationStatus(StrEnum):
    """Where a candidate stands. A pruned candidate has no fitness, never a fake zero."""

    PENDING = "pending"
    PARTIAL = "partial"
    COMPLETE = "complete"
    PRUNED = "pruned"


class PruneRecord(BaseModel):
    """Why a candidate was dropped before it was fully evaluated.

    Attributes:
        upper_bound: The best fitness the candidate could still reach.
        threshold: The k-th best complete fitness at that moment.
        iteration: Iteration in which the decision was taken.
        phase: Evaluation phase of the decision.
        skipped_stages: Stages (for example cases) that were never run.
        reason: Human readable rule that fired.
    """

    upper_bound: float
    threshold: float
    iteration: int
    phase: str
    skipped_stages: int = 0
    reason: str = "upper bound is below the k-th best complete fitness"


class EvaluationStats(BaseModel):
    """Descriptive statistics; a single score has unknown sample variance."""

    count: int
    mean: float | None
    variance: float | None


class RunProgress(BaseModel):
    """Versioned state shared by filesystem and SQLite checkpoints."""

    model_config = ConfigDict(extra="forbid")
    version: Literal[2] = 2
    run_id: str = Field(default_factory=lambda: str(uuid4()))
    context: EvaluationContext | None = None
    random_state: tuple[int, tuple[int, ...], float | None] | None = None
    policies: dict[str, Any] = Field(default_factory=dict)
    policy_types: dict[str, str] = Field(default_factory=dict)
    trials: list[Trial] = Field(default_factory=list)
    budget: ExperimentBudget | None = None
    prices: PriceBook | None = None
    calls: list[ProviderCall] = Field(default_factory=list)
    stop_reason: str | None = None
    has_complete_population: bool = False

    @field_validator("run_id")
    @classmethod
    def validate_run_id(cls, value: str) -> str:
        """Validate the namespace for reproducible descendant identifiers."""
        return str(UUID(value))

    def stats(self, genome_id: str, case_id: str, variant: str | None = None) -> EvaluationStats:
        """Aggregate completed scores for one candidate and case."""
        matches = [t for t in self.trials if t.genome_id == genome_id and t.case_id == case_id]
        if variant is None and matches:
            variant = matches[-1].variant
        scores = [t.score for t in matches if t.variant == variant and t.status == "complete" and t.score is not None]
        return EvaluationStats(
            count=len(scores),
            mean=mean(scores) if scores else None,
            variance=variance(scores) if len(scores) > 1 else None,
        )
