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
from contextvars import ContextVar
from dataclasses import dataclass, field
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


_PART_TOLERANCE = 1e-9

sample_index: ContextVar[int | None] = ContextVar("sample_index", default=None)
"""Index of the sample (repeat) of a case currently being taken, for scripted models."""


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
    partial: Mapping[str, Sequence[tuple[float, float]]] | None = None,
) -> tuple[float, float]:
    """Lowest and highest aggregate still reachable.

    Every repeat not yet scored may still end anywhere in ``[low, high]``. A
    ``partial`` repeat (its local part is known, the judge part is not) ends in
    its own ``(lowest, highest)`` interval. With all repeats present the two
    bounds equal :func:`aggregate_scores` exactly.
    """
    lows, highs = [], []
    for case_id in case_ids:
        scores = list(scores_by_case.get(case_id, ()))
        open_items = list((partial or {}).get(case_id, ()))
        missing = max(repeats - len(scores) - len(open_items), 0)
        lows.append((sum(scores) + sum(lo for lo, _ in open_items) + missing * low) / repeats)
        highs.append((sum(scores) + sum(hi for _, hi in open_items) + missing * high) / repeats)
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


@dataclass(frozen=True)
class LocalScore:
    """The cheap, local part of a two-part score, known before any judge call.

    Attributes:
        score: The local part, already on the fitness scale.
        judge_max: The most the judge part can still add.
        skip_judge: The local result already decides the case (an invalid
            response, or a local score too low to be worth a judge call). The
            case then scores exactly ``score``.
        diagnostics: Components to export, such as the rubric parts.
    """

    score: float
    judge_max: float = 0.0
    skip_judge: bool = False
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def bounds(self) -> tuple[float, float]:
        """Interval the case's final score lies in."""
        return self.score, self.score + (0.0 if self.skip_judge else self.judge_max)


@dataclass
class _OpenCase:
    case: Case
    repeat: int
    response: Any
    local: LocalScore


CaseInvoke = Callable[[SimpleSystemPromptPhenotype, Case], Awaitable[Outcome[Any]]]
CaseEvaluate = Callable[[Any, Case], Awaitable[Outcome[Any]]]
CaseJudge = Callable[[Any, Case, LocalScore], Awaitable[Outcome[float]]]


async def _unused_invoke(_phenotype: SimpleSystemPromptPhenotype) -> Any:
    raise RuntimeError("A panel genome evaluates per case, not through invoke()")


async def _unused_evaluate(_invocation: Any) -> float:
    raise RuntimeError("A panel genome evaluates per case, not through evaluate()")


class PanelPromptGenome(SimpleSystemPromptGenome[PanelInvocation]):
    """A system prompt scored on every case of a panel, one stage per case and repeat.

    Fitness is declared to lie in ``[0, 100]`` and per-case scores are checked
    against that range, because elimination is only sound if the range holds.

    With ``case_judge_function`` a case takes two stages. The first invokes the
    prompt and computes a :class:`LocalScore`; the second asks the judge for the
    remaining part unless the local score already settles the case. In between,
    the case is known to end in ``[local, local + judge_max]``, which is what lets
    :class:`~genai_opt.optimizer_engine.evaluation_policy.BoundedEvaluation` skip a
    judge call that cannot change who survives.

    Args:
        phenotype: The prompt and the model that runs it.
        panel: The cases every candidate is scored on.
        case_invoke_function: Runs the prompt on one case.
        case_evaluate_function: Scores one response for one case; in two-part
            mode it returns a :class:`LocalScore`.
        mutate_function: Rewrites the prompt.
        crossover_function: Merges two prompts.
        case_judge_function: Optional second stage returning the judge part.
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
        case_judge_function: CaseJudge | None = None,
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
        self._case_judge_function = case_judge_function
        self._timed_case_invoke = timed_operation(case_invoke_function)
        self._timed_case_evaluate = timed_operation(case_evaluate_function)
        self._timed_case_judge = timed_operation(case_judge_function) if case_judge_function else None
        self._case_results: list[CaseResult] = []
        self._open: _OpenCase | None = None
        self._extra: tuple[str, str] | None = None

    def sample_scores(self) -> dict[str, list[float]]:
        """Scores of every sample so far, by case, in the panel's case order."""
        scores: dict[str, list[float]] = {case_id: [] for case_id in self.panel.case_ids}
        for result in self._case_results:
            scores[result.case_id].append(result.score)
        return scores

    def sample_counts(self) -> dict[str, int]:
        """How many samples each case has so far."""
        return {case_id: len(scores) for case_id, scores in self.sample_scores().items()}

    def request_sample(self, case_id: str, reason: str) -> None:
        """Ask for one more independent sample of a case of an already complete evaluation.

        The new sample is taken by the next stages the genome is advanced through
        (one, or two when a judge stage exists), and the fitness is then recomputed
        from every sample, cases still weighing equally. The reason is kept in the
        sample's diagnostics so the decision can be audited.
        """
        if not self.has_complete_evaluation:
            raise ValueError("Extra samples are only taken for a complete evaluation")
        if case_id not in self.panel.case_ids:
            raise ValueError(f"Unknown case {case_id!r}")
        if self._extra is not None or self._open is not None:
            raise ValueError("The previous extra sample has not finished")
        self._extra = (case_id, reason)

    @property
    def is_resolved(self) -> bool:
        """Complete or pruned, and with no extra sample under way."""
        if self._pruned is None and (self._extra is not None or self._open is not None):
            return False
        return super().is_resolved

    @property
    def _parts(self) -> int:
        return 2 if self._case_judge_function is not None else 1

    def _plan(self) -> list[tuple[Case, int]]:
        return [(case, repeat) for repeat in range(self.panel.repeats) for case in self.panel.cases]

    @property
    def stage_count(self) -> int:
        """Cases times repeats, times two when a judge stage exists."""
        return len(self.panel.cases) * self.panel.repeats * self._parts

    def stages_done(self) -> int:
        """Stages finished so far in the current evaluation."""
        if self.has_complete_evaluation:
            return self.stage_count
        return len(self._case_results) * self._parts + (1 if self._open is not None else 0)

    def next_case_id(self) -> str | None:
        """The case the next stage will run."""
        if self._open is not None:
            return self._open.case.case_id
        if self._extra is not None:
            return self._extra[0]
        plan = self._plan()
        done = len(self._case_results)
        return plan[done][0].case_id if done < len(plan) else None

    def _clear_partial(self) -> None:
        self._case_results = []
        self._open = None
        self._extra = None

    def evaluation_bounds(self) -> tuple[float, float]:
        """The interval the final fitness is still guaranteed to lie in."""
        if self.has_complete_evaluation:
            return self.evaluation, self.evaluation
        if self.fitness_range is None:
            return -math.inf, math.inf
        by_case: dict[str, list[float]] = {}
        for result in self._case_results:
            by_case.setdefault(result.case_id, []).append(result.score)
        partial = {self._open.case.case_id: [self._open.local.bounds]} if self._open is not None else None
        low, high = self.fitness_range
        return score_bounds(by_case, self.panel.case_ids, self.panel.repeats, low, high, partial)

    async def _advance(self, emit: Emit) -> StageOutcome:
        if self._open is not None:
            return await self._judge_stage(self._open, emit)
        plan = self._plan()
        if self._extra is not None:
            case = next(c for c in self.panel.cases if c.case_id == self._extra[0])
            repeat = self.sample_counts()[case.case_id]
        else:
            index = len(self._case_results)
            if index >= len(plan):
                raise RuntimeError("This genome has no pending stage")
            case, repeat = plan[index]
        sample_index.set(repeat)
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
        response = serialize_value(invocation.value)
        if self._case_judge_function is None:
            score = float(evaluation.value)
            diagnostics = {**evaluation.diagnostics, **self._extra_info()}
        else:
            local: LocalScore = evaluation.value
            self._check_range(local.score, f"local score of case {case.case_id!r}")
            self._check_range(local.bounds[1], f"local bound of case {case.case_id!r}")
            diagnostics = {**local.diagnostics, **evaluation.diagnostics, "part": "local", **self._extra_info()}
            if not local.skip_judge and local.judge_max > 0:
                self._open = _OpenCase(case, repeat, invocation.value, local)
                await emit(evaluation)
                return StageOutcome(
                    response=invocation.value, score=None, diagnostics={**diagnostics, "repeat": repeat}
                )
            score = local.score
        self._check_range(score, f"score of case {case.case_id!r}")
        self._record(case, repeat, response, score, diagnostics)
        await emit(evaluation)
        return StageOutcome(response=invocation.value, score=score, diagnostics={**diagnostics, "repeat": repeat})

    async def _judge_stage(self, pending: _OpenCase, emit: Emit) -> StageOutcome:
        assert self._timed_case_judge is not None
        sample_index.set(pending.repeat)
        trial = _active_trial.get()
        judged: Operation = await self._timed(
            self._timed_case_judge(pending.response, pending.case, pending.local), "evaluate"
        )
        if trial is not None:
            trial.evaluation_id = str(judged.id)
        part = float(judged.value)
        if not -_PART_TOLERANCE <= part <= pending.local.judge_max + _PART_TOLERANCE:
            raise ValueError(f"judge part {part} is outside [0, {pending.local.judge_max}]")
        score = pending.local.score + part
        self._check_range(score, f"score of case {pending.case.case_id!r}")
        diagnostics = {
            **pending.local.diagnostics,
            **judged.diagnostics,
            "judge_part": part,
            "part": "judge",
            **self._extra_info(),
        }
        self._record(pending.case, pending.repeat, serialize_value(pending.response), score, diagnostics)
        await emit(judged)
        return StageOutcome(
            response=pending.response, score=score, diagnostics={**diagnostics, "repeat": pending.repeat}
        )

    def _extra_info(self) -> dict[str, Any]:
        return {"extra_sample": True, "reason": self._extra[1]} if self._extra is not None else {}

    def _record(self, case: Case, repeat: int, response: Any, score: float, diagnostics: dict[str, Any]) -> None:
        result = CaseResult(
            case_id=case.case_id, repeat=repeat, response=response, score=score, diagnostics=diagnostics
        )
        # A new list every time: copies of this genome must keep their own results.
        self._case_results = [*self._case_results, result]
        self._open = None
        if self._extra is not None or len(self._case_results) == len(self._plan()):
            self._extra = None
            self._finish()

    def _finish(self) -> None:
        results = list(self._case_results)
        suite = PanelInvocation(results=results)
        value = aggregate_scores(suite.scores_by_case(), self.panel.case_ids)
        self._set_invocation(suite)  # storing a new invocation drops partial state
        self._set_evaluation(value)
        self._case_results = results

    def _child(self, phenotype: SimpleSystemPromptPhenotype) -> Self:
        return self.__class__(
            phenotype=phenotype,
            panel=self.panel,
            case_invoke_function=self._case_invoke_function,
            case_evaluate_function=self._case_evaluate_function,
            mutate_function=self._mutate_function,
            crossover_function=self._crossover_function,
            case_judge_function=self._case_judge_function,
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
            case_judge_function=context.get("case_judge_function"),
        )
        genome._restore_runtime_state(data, invocation_schema=PanelInvocation)
        if genome.has_complete_evaluation:
            genome._case_results = list(genome.invocation.results)
        return genome
