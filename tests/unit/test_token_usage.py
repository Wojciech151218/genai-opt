"""Tests for counting agent tokens and scoring them with proximity."""

import asyncio
from types import SimpleNamespace

from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel

from genai_opt.adapters.langchain_agent_genome.functions import (
    count_usage_tokens,
    evaluate_many_function,
    evaluate_token_usage_function,
    invoke_agent_function,
    invoke_many_function,
)


def test_count_usage_tokens_sums_each_model_call():
    first = AIMessage(content="search", usage_metadata={"input_tokens": 10, "output_tokens": 2, "total_tokens": 12})
    second = AIMessage(content="answer", usage_metadata={"input_tokens": 20, "output_tokens": 5, "total_tokens": 25})
    payload = {
        "messages": [HumanMessage(content="q"), first, second],
        "structured_response": {"answer": "yes"},
    }

    assert count_usage_tokens([payload, payload]) == 74


def test_count_usage_tokens_adds_input_and_output_when_total_is_missing():
    payload = {"usage_metadata": {"input_tokens": 8, "output_tokens": 3}}

    assert count_usage_tokens(payload) == 11


def test_invoke_many_records_tokens_used_on_the_suite():
    class Item(BaseModel):
        answer: str

    class Suite(BaseModel):
        answers: list[Item]
        tokens_used: int = 0

    class Agent:
        async def ainvoke(self, _payload, config=None):
            return {
                "messages": [
                    AIMessage(
                        content="ok",
                        usage_metadata={"input_tokens": 3, "output_tokens": 4, "total_tokens": 7},
                    )
                ],
                "structured_response": Item(answer="ok"),
            }

    invoke = invoke_many_function(
        [invoke_agent_function("one", Item), invoke_agent_function("two", Item)],
        Suite,
    )
    result = asyncio.run(invoke(SimpleNamespace(agent=Agent())))

    assert [item.answer for item in result.value.answers] == ["ok", "ok"]
    assert result.value.tokens_used == 14


def test_token_evaluator_scales_proximity_by_context_fraction():
    class Suite(BaseModel):
        tokens_used: int

    async def proximity(_: Suite) -> float:
        return 50.0

    context_window = 128_000
    evaluate = evaluate_many_function(
        {"proximity": proximity, "tokens": evaluate_token_usage_function()},
        combiner=lambda scores: scores["proximity"] * ((context_window - scores["tokens"]) / context_window),
    )

    result = asyncio.run(evaluate(Suite(tokens_used=12_800)))

    assert result.value == 45.0
    assert result.raw["scores"] == {"proximity": 50.0, "tokens": 12_800.0}
