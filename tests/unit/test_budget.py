"""Concurrency, cancellations, retries and missing billing information."""

import asyncio
from decimal import Decimal

import pytest
from langchain_core.messages import AIMessage

from genai_opt.optimizer_engine import BudgetExceeded, BudgetManager, ExperimentBudget, ModelPrice, PriceBook
from genai_opt.optimizer_engine.budget.manager import operation_scope, tracked_ainvoke


class Provider:
    def __init__(self):
        self.model = "a"
        self.max_tokens = 5
        self.max_retries = 0
        self.started = 0
        self.active = 0
        self.peak = 0
        self.entered = asyncio.Event()
        self.release = asyncio.Event()

    async def ainvoke(self, result):
        self.started += 1
        self.active += 1
        self.peak = max(self.peak, self.active)
        self.entered.set()
        try:
            await self.release.wait()
            if isinstance(result, Exception):
                raise result
            return result
        finally:
            self.active -= 1


def response():
    return AIMessage(content="ok", usage_metadata={"input_tokens": 4, "output_tokens": 2, "total_tokens": 6})


def test_retry_and_another_model_in_one_operation():
    prices = PriceBook(
        version="v1",
        effective_date="2026-01-01",
        rates={"a": ModelPrice(input_usd=1, output_usd=2), "b": ModelPrice(input_usd=3, output_usd=5)},
    )
    manager = BudgetManager(ExperimentBudget(max_calls=3), prices)

    async def run():
        provider = Provider()
        provider.release.set()
        with manager.phase_scope("evaluate_population", 1, "validation"), operation_scope("g", "invoke"):
            with pytest.raises(TimeoutError):
                await tracked_ainvoke(provider, provider, TimeoutError())
            await tracked_ainvoke(provider, provider, response())
            provider.model = "b"
            await tracked_ainvoke(provider, provider, response())
            with pytest.raises(BudgetExceeded):
                await tracked_ainvoke(provider, provider, response())
        assert provider.started == 3

    asyncio.run(run())
    assert manager.summary().cost_usd == Decimal("0.000030")
    assert not manager.summary().cost_complete
    assert [c.attempt for c in manager.calls] == [1, 2, 3]
    assert len({c.operation_id for c in manager.calls}) == 1
    assert [c.status for c in manager.calls] == ["error", "success", "success"]


@pytest.mark.parametrize("resource", ["max_calls", "max_tokens", "max_cost_usd"])
def test_only_one_task_gets_last_reservation(resource):
    limits = {resource: {"max_calls": 1, "max_tokens": 10, "max_cost_usd": "0.000010"}[resource]}
    manager = BudgetManager(
        ExperimentBudget(input_bounds={"a": 5}, **limits),
        PriceBook(version="test", effective_date="2026-01-01", rates={"a": ModelPrice(input_usd=1, output_usd=1)}),
    )

    async def run():
        provider = Provider()
        with manager.phase_scope("evaluate_population", 0, "train"), operation_scope("g", "invoke"):
            first = asyncio.create_task(tracked_ainvoke(provider, provider, response()))
            await asyncio.wait_for(provider.entered.wait(), timeout=1)
            with pytest.raises(BudgetExceeded, match=resource):
                await tracked_ainvoke(provider, provider, response())
            provider.release.set()
            await first
            assert provider.started == 1 and manager.calls[0].status == "success"

    asyncio.run(run())


def test_cancelled_and_missing_usage_charge_reservations_without_inventing_usage():
    manager = BudgetManager(ExperimentBudget(max_tokens=20, input_bounds={"a": 5}, max_concurrency=1))

    async def run():
        provider = Provider()
        with manager.phase_scope("evaluate_population", 0, "train"), operation_scope("g", "invoke"):
            first = asyncio.create_task(tracked_ainvoke(provider, provider, response()))
            await asyncio.wait_for(provider.entered.wait(), timeout=1)
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            provider.release.set()
            await asyncio.wait_for(tracked_ainvoke(provider, provider, AIMessage(content="no metadata")), timeout=1)
            with pytest.raises(BudgetExceeded):
                await tracked_ainvoke(provider, provider, response())

    asyncio.run(run())
    assert not manager.summary().usage_complete
    assert [c.status for c in manager.calls] == ["cancelled", "success"]
    assert all(c.charged_tokens == 10 and c.tokens_in is None and c.cost_usd is None for c in manager.calls)


def test_concurrency_is_limited_without_dropping_work():
    manager = BudgetManager(ExperimentBudget(max_concurrency=2))

    async def run():
        provider = Provider()
        with manager.phase_scope("evaluate_population", 0, "train"), operation_scope("g", "invoke"):
            tasks = [asyncio.create_task(tracked_ainvoke(provider, provider, response())) for _ in range(5)]
            await asyncio.wait_for(provider.entered.wait(), timeout=1)
            provider.release.set()
            await asyncio.gather(*tasks)
        assert provider.peak == 2 and provider.started == 5 and provider.active == 0

    asyncio.run(run())


def test_external_validation_has_its_own_quota_after_training_stops():
    manager = BudgetManager(
        ExperimentBudget(max_calls=2, allocations={"train": {"max_calls": 1}, "validation": {"max_calls": 1}})
    )

    async def run():
        provider = Provider()
        provider.release.set()
        for split in ("train", "validation", "train"):
            with manager.phase_scope("generation", 0, split):
                if provider.started < 2:
                    await tracked_ainvoke(provider, provider, response())
                with pytest.raises(BudgetExceeded):
                    await tracked_ainvoke(provider, provider, response())
        assert provider.started == 2

    asyncio.run(run())
    assert [call.split for call in manager.calls] == ["train", "validation"]
