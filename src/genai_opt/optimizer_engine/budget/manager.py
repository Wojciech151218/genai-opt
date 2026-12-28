"""Reserve before dispatch, settle each provider attempt exactly once."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Literal, NoReturn
from uuid import uuid4

from pydantic import BaseModel, Field, model_validator

from genai_opt.optimizer_engine.budget.pricing import PriceBook, ProviderCall, Split, UsageSummary
from genai_opt.optimizer_engine.operation import LLMMetadata


class BudgetExceededError(RuntimeError):
    """No more requests may be scheduled for this run."""


BudgetExceeded = BudgetExceededError


class BudgetLimits(BaseModel, frozen=True, extra="forbid"):
    """A resource ceiling, optionally divided into independent split quotas."""

    max_calls: int | None = Field(default=None, ge=0)
    max_tokens: int | None = Field(default=None, ge=0)
    max_cost_usd: Decimal | None = Field(default=None, ge=0)


class ExperimentBudget(BudgetLimits, frozen=True):
    """Hard limits require one attempt per dispatch and trusted provider bounds.

    ``input_bounds`` maps model names to guaranteed input ceilings (e.g. the
    provider's context window including tool schemas), never sample averages.
    A split configuration partitions each globally limited resource explicitly.
    """

    max_concurrency: int | None = Field(default=None, gt=0)
    input_bounds: dict[str, int] = Field(default_factory=dict)
    allocations: dict[Split, BudgetLimits] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_allocations(self) -> ExperimentBudget:
        """Reject overcommitted or unbounded partitions."""
        if any(v <= 0 for v in self.input_bounds.values()):
            raise ValueError("input_bounds must be positive")
        for name in BudgetLimits.model_fields:
            cap = getattr(self, name)
            parts = [getattr(part, name) for part in self.allocations.values()]
            if cap is not None and (None in parts or sum(parts) > cap):
                raise ValueError(f"Invalid allocations for {name}")
        return self


@dataclass(eq=False)
class _Request:
    model: str | None
    tokens_in: int = 0
    tokens_out: int = 0
    cost: Decimal = Decimal(0)
    result: Any = None


@dataclass
class _OperationScope:
    genome_id: str
    role: str
    operation_id: str = field(default_factory=lambda: str(uuid4()))
    calls: list[ProviderCall] = field(default_factory=list)


_manager: ContextVar[BudgetManager | None] = ContextVar("budget_manager", default=None)
_scope: ContextVar[_OperationScope | None] = ContextVar("operation_scope", default=None)


@contextmanager
def operation_scope(genome_id: str, kind: str) -> Iterator[_OperationScope]:
    """Group nested calls by genome operation, including failed attempts."""
    scope = _OperationScope(genome_id, {"invoke": "generation", "evaluate": "judge"}.get(kind, kind))
    token = _scope.set(scope)
    try:
        yield scope
    finally:
        _scope.reset(token)


class BudgetManager:
    """One run's ledger. Reservations are synchronous within the engine's event loop."""

    def __init__(self, budget: ExperimentBudget | None = None, prices: PriceBook | None = None):
        self.budget = budget
        self.prices = prices
        self.calls: list[ProviderCall] = []
        self.completed_operations: list[Any] = []
        self.stop_reason: str | None = None
        self.split: Split = "train"
        self.iteration = 0
        self.phase = ""
        self._pending: list[_Request] = []
        self._gate: asyncio.Semaphore | None = None
        self._spent: dict[Split, tuple[int, int, Decimal]] = {}

    def restore(self, calls: list[ProviderCall], stop_reason: str | None) -> None:
        """Reconstruct settled spend, including conservatively charged unknowns."""
        self.calls = calls
        self.stop_reason = stop_reason
        self._spent.clear()
        for call in calls:
            self._charge(call)

    def _charge(self, call: ProviderCall) -> None:
        n, t, c = self._spent.get(call.split, (0, 0, Decimal(0)))
        self._spent[call.split] = n + 1, t + call.charged_tokens, c + call.charged_usd

    @contextmanager
    def phase_scope(self, phase: str, iteration: int, split: Split) -> Iterator[None]:
        """Bind the manager for all tasks spawned in one phase."""
        if self._pending or _manager.get() is self:
            raise RuntimeError("Cannot overlap phases on one budget manager")
        if split != self.split and self.budget and self.budget.allocations:
            self.stop_reason = None
        self.completed_operations = []
        self.phase, self.iteration, self.split = phase, iteration, split
        if self.budget and self.budget.max_concurrency:
            self._gate = asyncio.Semaphore(self.budget.max_concurrency)
        token = _manager.set(self)
        try:
            yield
        finally:
            _manager.reset(token)

    def summary(self, role: str | None = None) -> UsageSummary:
        """Report measured totals, distinct from the conservative budget charge."""
        return UsageSummary.from_calls([c for c in self.calls if role is None or c.role == role])

    def _deny(self, reason: str) -> NoReturn:
        self.stop_reason = reason
        raise BudgetExceeded(reason)

    def _reserve(self, llm: Any) -> _Request:
        if self.stop_reason:
            raise BudgetExceeded(self.stop_reason)
        model = getattr(llm, "model_name", None) or getattr(llm, "model", None)
        request = _Request(model)
        budget = self.budget
        if budget is not None:
            if budget.allocations and self.split not in budget.allocations:
                self._deny(f"No allocation for {self.split}")
            limits = budget.allocations.get(self.split, budget)
            if budget.allocations:
                n, t, c = self._spent.get(self.split, (0, 0, Decimal(0)))
            else:
                n = len(self.calls)
                t = sum(spend[1] for spend in self._spent.values())
                c = sum((spend[2] for spend in self._spent.values()), Decimal(0))
            if (
                any(getattr(limits, k) is not None for k in BudgetLimits.model_fields)
                and getattr(llm, "max_retries", None) != 0
            ):
                self._deny("Hard limits require max_retries=0")
            if limits.max_calls is not None and n + len(self._pending) >= limits.max_calls:
                self._deny("max_calls")
            if limits.max_tokens is not None or limits.max_cost_usd is not None:
                request.tokens_in = budget.input_bounds.get(model or "", 0)
                request.tokens_out = getattr(llm, "max_tokens", None) or 0
                if not request.tokens_in or request.tokens_out <= 0:
                    self._deny("Hard limits require input_bounds and max_tokens on the model")
                reserved = sum(p.tokens_in + p.tokens_out for p in self._pending)
                if (
                    limits.max_tokens is not None
                    and t + reserved + request.tokens_in + request.tokens_out > limits.max_tokens
                ):
                    self._deny("max_tokens")
                if limits.max_cost_usd is not None:
                    if not self.prices or model not in self.prices.rates:
                        self._deny("Missing model price")
                    assert self.prices is not None
                    request.cost = self.prices.rates[model].cost(request.tokens_in, request.tokens_out)
                    if c + sum(p.cost for p in self._pending) + request.cost > limits.max_cost_usd:
                        self._deny("max_cost_usd")
        self._pending.append(request)
        return request

    def _record(
        self,
        scope: _OperationScope,
        metadata: LLMMetadata | None,
        elapsed: float,
        request: _Request,
        status: Literal["success", "parse_error", "error", "cancelled"],
    ) -> ProviderCall:
        """Log one attempt, never interpreting absent usage as a free response."""
        model = request.model or (metadata.model if metadata else None)
        call = ProviderCall(
            operation_id=scope.operation_id,
            genome_id=scope.genome_id,
            role=scope.role,
            iteration=self.iteration,
            phase=self.phase,
            split=self.split,
            attempt=len(scope.calls) + 1,
            model=model,
            status=status,
            duration_seconds=elapsed,
        )
        if metadata:
            call.reported_model = metadata.model
            call.tokens_in, call.tokens_out = metadata.tokens_in, metadata.tokens_out
            if metadata.cost is not None:
                call.cost_usd = Decimal(str(metadata.cost))
            elif self.prices and model is not None and model in self.prices.rates:
                call.cost_usd = self.prices.rates[model].cost(metadata.tokens_in, metadata.tokens_out)
            if request.tokens_in and (
                metadata.tokens_in > request.tokens_in or metadata.tokens_out > request.tokens_out
            ):
                self.stop_reason = "Provider exceeded declared token bounds"
        call.charged_tokens = metadata.total_tokens if metadata else request.tokens_in + request.tokens_out
        call.charged_usd = call.cost_usd if call.cost_usd is not None else request.cost
        self.calls.append(call)
        scope.calls.append(call)
        self._charge(call)
        return call

    @contextmanager
    def _attempt(self, llm: Any, scope: _OperationScope) -> Iterator[_Request]:
        request = self._reserve(llm)
        started = time.perf_counter()
        status: Literal["success", "parse_error", "error", "cancelled"] = "error"
        try:
            yield request
            status = (
                "parse_error" if isinstance(request.result, dict) and request.result.get("parsing_error") else "success"
            )
        except asyncio.CancelledError:
            status = "cancelled"
            raise
        finally:
            self._pending.remove(request)
            raw = request.result.get("raw") if isinstance(request.result, dict) else request.result
            metadata: LLMMetadata | None
            try:
                metadata = LLMMetadata.from_ai_message(raw)
            except ValueError:
                metadata = None
            self._record(scope, metadata, time.perf_counter() - started, request, status)
        if self.stop_reason == "Provider exceeded declared token bounds":
            raise BudgetExceeded(self.stop_reason)


def finish_operation(scope: _OperationScope, operation: Any) -> None:
    """Link calls to the returned ID, supporting legacy single-call metadata."""
    manager = _manager.get()
    if manager is None:
        return
    metadata = operation.llm_metadata
    if not scope.calls and metadata is not None:
        manager._record(scope, metadata, operation.duration_seconds, _Request(metadata.model), "success")
    for call in scope.calls:
        call.operation_id = str(operation.id)
    operation.provider_calls = scope.calls
    manager.completed_operations.append(operation)
    if metadata is not None and len(scope.calls) == 1 and scope.calls[0].cost_usd is not None:
        metadata.cost = float(scope.calls[0].cost_usd)


async def tracked_ainvoke(llm: Any, chain: Any, inputs: Any) -> Any:
    """Dispatch one async model attempt under the active phase budget."""
    manager, scope = _manager.get(), _scope.get()
    if manager is None:
        return await chain.ainvoke(inputs)
    if scope is None:
        scope = _OperationScope("external", manager.phase)
    if manager._gate:
        await manager._gate.acquire()
    try:
        with manager._attempt(llm, scope) as request:
            request.result = await chain.ainvoke(inputs)
            return request.result
    finally:
        if manager._gate:
            manager._gate.release()


def tracked_invoke(llm: Any, chain: Any, inputs: Any) -> Any:
    """Dispatch one synchronous attempt in a serial reproduction or mutation phase."""
    manager, scope = _manager.get(), _scope.get()
    if manager is None:
        return chain.invoke(inputs)
    if scope is None:
        scope = _OperationScope("external", manager.phase)
    with manager._attempt(llm, scope) as request:
        request.result = chain.invoke(inputs)
        return request.result
