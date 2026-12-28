"""A shared mechanism for evaluating one candidate on a panel of cases.

A *case* is one task instance (for haiku, one theme). A *panel* is a fixed list
of cases, optionally repeated, that every candidate is scored on, so scores are
comparable. A candidate's fitness is built in two steps: repeats within a case
are averaged first, then the cases are averaged with equal weight.

A service error is never a zero. A case without any completed score makes the
whole aggregate undefined (:class:`IncompleteCaseScoresError`) instead of dragging the
mean down.

:class:`PanelPromptGenome` evaluates one case (and repeat) per *stage*. After
every stage it knows the interval its final fitness can still fall in, which is
what :class:`~genai_opt.optimizer_engine.evaluation_policy.BoundedEvaluation`
uses to stop spending on candidates that cannot qualify.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any, Literal, Self

from pydantic import BaseModel, Field, model_validator

from genai_opt.adapters.simple_system_prompt_genome import SimpleSystemPromptGenome, SimpleSystemPromptPhenotype
from genai_opt.adapters.simple_system_prompt_genome.helpers import llm_from_config
from genai_opt.optimizer_engine.genome import Emit, StageOutcome
from genai_opt.optimizer_engine.history import _active_trial
from genai_opt.optimizer_engine.operation import Operation
from genai_opt.optimizer_engine.serialization import serialize_value
from genai_opt.optimizer_engine.utils.timed_operation import Outcome, timed_operation

Split = Literal["train", "validation", "test"]


class IncompleteCaseScoresError(ValueError):
    """A case has no completed score, so no fair aggregate exists."""


class Case(BaseModel, frozen=True):
    """One task instance.

    Attributes:
        case_id: Unique within a panel and stable across runs.
        text: What the candidate is asked about.
        group: Cases that are paraphrases or variants of one another share a
            group, and a group must never appear in two splits.
    """

    case_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    group: str = Field(min_length=1)


class CasePanel(BaseModel, frozen=True):
    """A named, versioned, fixed set of cases for one data split.

    Attributes:
        name: Human readable panel name.
        split: ``train``, ``validation`` or ``test``.
        cases: The cases, in evaluation order.
        repeats: How many independent samples each case receives.
        version: Bump when the cases change on purpose.
    """

    name: str
    split: Split
    cases: tuple[Case, ...]
    repeats: int = Field(default=1, ge=1)
    version: str = "1"

    @model_validator(mode="after")
    def _validate(self) -> Self:
        if not self.cases:
            raise ValueError("A panel needs at least one case")
        ids = [case.case_id for case in self.cases]
        if len(set(ids)) != len(ids):
            raise ValueError("Case ids must be unique within a panel")
        return self

    @property
    def case_ids(self) -> list[str]:
        """Case identifiers in evaluation order."""
        return [case.case_id for case in self.cases]

    def fingerprint(self) -> str:
        """Short content hash. Changes whenever a case, the repeats or the version change."""
        payload = json.dumps(
            {
                "name": self.name,
                "version": self.version,
                "repeats": self.repeats,
                "cases": [[c.case_id, c.text, c.group] for c in self.cases],
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:12]


def assert_disjoint_groups(*panels: CasePanel) -> None:
    """Fail when any group occurs in more than one panel, which would leak test data."""
    seen: dict[str, str] = {}
    for panel in panels:
        for group in {case.group for case in panel.cases}:
            if group in seen and seen[group] != panel.name:
                raise ValueError(f"Group {group!r} appears in both {seen[group]!r} and {panel.name!r}")
            seen[group] = panel.name


def aggregate_scores(scores_by_case: Mapping[str, Sequence[float]], case_ids: Sequence[str]) -> float:
    """Mean over cases of the mean over each case's repeats.

    Cases count equally whatever number of repeats they have. Raises
    :class:`IncompleteCaseScoresError` if any case has no score or a score is not finite.
    """
    case_means = []
    for case_id in case_ids:
        scores = list(scores_by_case.get(case_id, ()))
        if not scores:
            raise IncompleteCaseScoresError(f"Case {case_id!r} has no completed score")
        if not all(math.isfinite(score) for score in scores):
            raise IncompleteCaseScoresError(f"Case {case_id!r} has a non-finite score")
        case_means.append(sum(scores) / len(scores))
    return sum(case_means) / len(case_means)


def score_bounds(
    scores_by_case: Mapping[str, Sequence[float]],
    case_ids: Sequence[str],
    repeats: int,
    low: float,
    high: float,
) -> tuple[float, float]:
    """Lowest and highest aggregate still reachable.

    Every repeat not yet scored may still end anywhere in ``[low, high]``. With
    all repeats present the two bounds equal :func:`aggregate_scores` exactly.
    """
    lows, highs = [], []
    for case_id in case_ids:
        scores = list(scores_by_case.get(case_id, ()))
        missing = max(repeats - len(scores), 0)
        total = sum(scores)
        lows.append((total + missing * low) / repeats)
        highs.append((total + missing * high) / repeats)
    return sum(lows) / len(lows), sum(highs) / len(highs)


class CaseResult(BaseModel):
    """The outcome of one stage: one case, one repeat."""

    case_id: str
    repeat: int
    response: Any = None
    score: float
    diagnostics: dict[str, Any] = Field(default_factory=dict)


class PanelInvocation(BaseModel):
    """The invocation of a panel genome: every stage result, in order."""

    results: list[CaseResult] = Field(default_factory=list)

    def valid_share(self) -> float:
        """Share of stages whose response had a valid form (reported next to the score)."""
        if not self.results:
            return 0.0
        return sum(bool(r.diagnostics.get("valid_structure")) for r in self.results) / len(self.results)

    def scores_by_case(self) -> dict[str, list[float]]:
        """Scores grouped by case, repeats in order."""
        grouped: dict[str, list[float]] = {}
        for result in self.results:
            grouped.setdefault(result.case_id, []).append(result.score)
        return grouped


CaseInvoke = Callable[[SimpleSystemPromptPhenotype, Case], Awaitable[Outcome[Any]]]
CaseEvaluate = Callable[[Any, Case], Awaitable[Outcome[float]]]


async def _unused_invoke(_phenotype: SimpleSystemPromptPhenotype) -> Any:
    raise RuntimeError("A panel genome evaluates per case, not through invoke()")


async def _unused_evaluate(_invocation: Any) -> float:
    raise RuntimeError("A panel genome evaluates per case, not through evaluate()")


class PanelPromptGenome(SimpleSystemPromptGenome[PanelInvocation]):
    """A system prompt scored on every case of a panel, one stage per case and repeat.

    Fitness is declared to lie in ``[0, 100]`` and per-case scores are checked
    against that range, because elimination is only sound if the range holds.

    Args:
        phenotype: The prompt and the model that runs it.
        panel: The cases every candidate is scored on.
        case_invoke_function: Runs the prompt on one case.
        case_evaluate_function: Scores one response for one case.
        mutate_function: Rewrites the prompt.
        crossover_function: Merges two prompts.
    """

    fitness_range = (0.0, 100.0)

    def __init__(
        self,
        phenotype: SimpleSystemPromptPhenotype,
        *,
        panel: CasePanel,
        case_invoke_function: CaseInvoke,
        case_evaluate_function: CaseEvaluate,
        mutate_function: Any,
        crossover_function: Any,
    ):
        super().__init__(
            phenotype=phenotype,
            invocation_schema=PanelInvocation,
            invoke_function=_unused_invoke,
            evaluate_function=_unused_evaluate,
            mutate_function=mutate_function,
            crossover_function=crossover_function,
        )
        self.panel = panel
        self._case_invoke_function = case_invoke_function
        self._case_evaluate_function = case_evaluate_function
        self._timed_case_invoke = timed_operation(case_invoke_function)
        self._timed_case_evaluate = timed_operation(case_evaluate_function)
        self._case_results: list[CaseResult] = []

    def _plan(self) -> list[tuple[Case, int]]:
        return [(case, repeat) for repeat in range(self.panel.repeats) for case in self.panel.cases]

    @property
    def stage_count(self) -> int:
        """Cases times repeats."""
        return len(self.panel.cases) * self.panel.repeats

    def stages_done(self) -> int:
        """Stages scored so far in the current evaluation."""
        return self.stage_count if self.has_complete_evaluation else len(self._case_results)

    def next_case_id(self) -> str | None:
        """The case the next stage will run."""
        plan = self._plan()
        done = len(self._case_results)
        return plan[done][0].case_id if done < len(plan) else None

    def _clear_partial(self) -> None:
        self._case_results = []

    def evaluation_bounds(self) -> tuple[float, float]:
        """The interval the final fitness is still guaranteed to lie in."""
        if self.has_complete_evaluation:
            return self.evaluation, self.evaluation
        by_case: dict[str, list[float]] = {}
        for result in self._case_results:
            by_case.setdefault(result.case_id, []).append(result.score)
        if self.fitness_range is None:
            return -math.inf, math.inf
        low, high = self.fitness_range
        return score_bounds(by_case, self.panel.case_ids, self.panel.repeats, low, high)

    async def _advance(self, emit: Emit) -> StageOutcome:
        plan = self._plan()
        index = len(self._case_results)
        if index >= len(plan):
            raise RuntimeError("This genome has no pending stage")
        case, repeat = plan[index]
        trial = _active_trial.get()
        invocation: Operation = await self._timed(self._timed_case_invoke(self.phenotype, case), "invoke")
        if trial is not None:
            trial.invocation_id = str(invocation.id)
            trial.response = serialize_value(invocation.value)
            trial.status = "invoked"
        await emit(invocation)
        evaluation: Operation = await self._timed(self._timed_case_evaluate(invocation.value, case), "evaluate")
        if trial is not None:
            trial.evaluation_id = str(evaluation.id)
        score = float(evaluation.value)
        self._check_range(score, f"score of case {case.case_id!r}")
        result = CaseResult(
            case_id=case.case_id,
            repeat=repeat,
            response=serialize_value(invocation.value),
            score=score,
            diagnostics=evaluation.diagnostics,
        )
        # A new list every time: copies of this genome must keep their own results.
        self._case_results = [*self._case_results, result]
        await emit(evaluation)
        if len(self._case_results) == len(plan):
            self._finish()
        return StageOutcome(
            response=invocation.value,
            score=score,
            diagnostics={**evaluation.diagnostics, "repeat": repeat},
        )

    def _finish(self) -> None:
        suite = PanelInvocation(results=list(self._case_results))
        value = aggregate_scores(suite.scores_by_case(), self.panel.case_ids)
        self._set_invocation(suite)
        self._set_evaluation(value)

    def _child(self, phenotype: SimpleSystemPromptPhenotype) -> Self:
        return self.__class__(
            phenotype=phenotype,
            panel=self.panel,
            case_invoke_function=self._case_invoke_function,
            case_evaluate_function=self._case_evaluate_function,
            mutate_function=self._mutate_function,
            crossover_function=self._crossover_function,
        )

    @classmethod
    def _from_json(cls, data: dict[str, Any], **context: Any) -> Self:
        names = ("panel", "case_invoke_function", "case_evaluate_function", "mutate_function", "crossover_function")
        missing = [name for name in names if context.get(name) is None]
        if missing:
            raise ValueError(f"Missing restore context for PanelPromptGenome: {', '.join(missing)}")
        llm = context.get("llm")
        if llm is None:
            llm = llm_from_config(data["llm_config"], api_key=context.get("api_key"))
        genome = cls(
            phenotype=SimpleSystemPromptPhenotype(system_prompt=data["system_prompt"], llm=llm),
            panel=context["panel"],
            case_invoke_function=context["case_invoke_function"],
            case_evaluate_function=context["case_evaluate_function"],
            mutate_function=context["mutate_function"],
            crossover_function=context["crossover_function"],
        )
        genome._restore_runtime_state(data, invocation_schema=PanelInvocation)
        return genome
